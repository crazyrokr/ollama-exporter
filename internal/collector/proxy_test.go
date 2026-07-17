package collector

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	io_prometheus_client "github.com/prometheus/client_model/go"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/crazyrokr/ollama-exporter/internal/config"
	"github.com/crazyrokr/ollama-exporter/internal/metrics"
	"github.com/crazyrokr/ollama-exporter/internal/ollama"
)

// nopReadCloser wraps an io.Reader to implement io.ReadCloser with a no-op Close.
type nopReadCloser struct {
	*bytes.Reader
}

func (nopReadCloser) Close() error { return nil }

// histSampleCount sums the SampleCount across all label combinations for a
// histogram metric family gathered from reg.
func histSampleCount(t *testing.T, reg *prometheus.Registry, name string) uint64 { //nolint:unparam // always receives the histogram metric name at call site
	t.Helper()
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs {
		if mf.GetName() == name && mf.GetType() == io_prometheus_client.MetricType_HISTOGRAM {
			var total uint64
			for _, m := range mf.GetMetric() {
				total += m.GetHistogram().GetSampleCount()
			}
			return total
		}
	}
	return 0
}

// proxyHistSampleCount is a convenience wrapper for the proxy-side metric.
func proxyHistSampleCount(t *testing.T, reg *prometheus.Registry) uint64 {
	t.Helper()
	return histSampleCount(t, reg, "ollama_proxy_request_duration_seconds")
}

// upstreamHistSampleCount is a convenience wrapper for the upstream-reported metric.
func upstreamHistSampleCount(t *testing.T, reg *prometheus.Registry) uint64 {
	t.Helper()
	return histSampleCount(t, reg, "ollama_upstream_request_duration_seconds")
}

// newTestProxy builds a Proxy with the given exclude paths wired to a noop
// show server (model cache falls back gracefully on 404).
func newTestProxy(t *testing.T, excludePaths []string) (*Proxy, *prometheus.Registry) {
	t.Helper()

	// Show server returns a valid response so model cache labels are populated.
	showSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/show" {
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama", QuantizationLevel: "Q4_K_M"},
			})
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(showSrv.Close)

	reg := prometheus.NewRegistry()
	m := metrics.New(reg)
	mc := NewModelCache(ollama.NewClient(showSrv.URL, false))

	excluded := make(map[string]struct{}, len(excludePaths))
	for _, p := range excludePaths {
		excluded[p] = struct{}{}
	}

	proxy := &Proxy{
		cfg:          &config.Config{},
		metrics:      m,
		mc:           mc,
		excludePaths: excluded,
	}
	return proxy, reg
}

// getMetricValue extracts the numeric value from any metric type.
func getMetricValue(m *io_prometheus_client.Metric) float64 {
	if v := m.GetGauge(); v != nil {
		return v.GetValue()
	}
	if v := m.GetCounter(); v != nil {
		return v.GetValue()
	}
	if v := m.GetHistogram(); v != nil {
		return v.GetSampleSum()
	}
	return 0
}

// noop is a trivial upstream handler that always returns 200.
var noop = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
})

func TestProxy_InferencePath_RecordsMetrics(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	handler := proxy.instrumentedHandler(noop)

	body, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	req := httptest.NewRequest(http.MethodPost, "/api/chat", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, req)

	count := proxyHistSampleCount(t, reg)
	if count != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d after /api/chat, want 1", count)
	}
	got := upstreamHistSampleCount(t, reg)
	if got != 0 {
		t.Errorf("upstream_request_duration_seconds sample count = %d (should be 0 — no response body inspected in this test)", got)
	}
}

func TestProxy_ExcludedInternalPath_DoesNotRecordMetrics(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	handler := proxy.instrumentedHandler(noop)

	req := httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, req)

	got1 := proxyHistSampleCount(t, reg)
	got2 := upstreamHistSampleCount(t, reg)
	if got1 != 0 {
		t.Errorf("proxy_request_duration_seconds sample count = %d (want 0)", got1)
	}
	if got2 != 0 {
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 0)", got2)
	}
}

func TestProxy_CustomExcludedPath_DoesNotRecordMetrics(t *testing.T) {
	customExclude := []string{"/api/custom-health"}
	proxy, reg := newTestProxy(t, customExclude)

	handler := proxy.instrumentedHandler(noop)

	req := httptest.NewRequest(http.MethodGet, "/api/custom-health", nil)
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, req)

	got1 := proxyHistSampleCount(t, reg)
	got2 := upstreamHistSampleCount(t, reg)
	if got1 != 0 {
		t.Errorf("proxy_request_duration_seconds sample count = %d (want 0)", got1)
	}
	if got2 != 0 {
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 0)", got2)
	}
}

func TestProxy_ExcludedPath_StillProxiesRequest(t *testing.T) {
	// Ensure excluded paths are still forwarded to the upstream (not dropped).
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, _ := newTestProxy(t, defaultExclude)

	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTeapot) // distinctive sentinel value
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, req)

	if rr.Code != http.StatusTeapot {
		t.Errorf("upstream status = %d, want %d (request must still be proxied)", rr.Code, http.StatusTeapot)
	}
}

// v1UsageBody constructs a JSON byte slice for an Ollama /v1/* usage response.
func v1UsageBody(id, obj, model string, promptTokens, completionTokens, totalTime, promptTime, completionTime int64) []byte {
	b, _ := json.Marshal(map[string]interface{}{
		"id":     id,
		"object": obj,
		"model":  model,
		"usage": map[string]interface{}{
			"prompt_tokens":     promptTokens,
			"completion_tokens": completionTokens,
			"total_tokens":      promptTokens + completionTokens,
			"total_time":        float64(totalTime),
			"prompt_time":       float64(promptTime),
			"completion_time":   float64(completionTime),
		},
	})
	return b
}

// makeV1Resp builds a fake http.Response whose Body contains the given v1-style JSON.
func makeV1Resp(path string, body []byte) *http.Response {
	return &http.Response{
		Status:        "200 OK",
		StatusCode:    http.StatusOK,
		Body:          nopReadCloser{bytes.NewReader(body)},
		ContentLength: int64(len(body)),
		Request:       httptest.NewRequest(http.MethodPost, path, bytes.NewReader(body)),
	}
}

func TestProxy_V1ChatCompletionPath_RecordsMetrics(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	count := proxyHistSampleCount(t, reg)
	if count != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", count)
	}

	resp := makeV1Resp("/v1/chat/completions", v1UsageBody("chatcmpl-123", "chat.completion", "llama3:8b", 10, 50, 2000, 300, 1700))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}

	defer resp.Body.Close()

	gotProxy := proxyHistSampleCount(t, reg)
	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotProxy != 1 { // only the handler fired once
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}
	if gotUpstream != 1 { // only modifyResponse recorded this
		t.Errorf("upstream_request_duration_seconds sample count = %d, want 1", gotUpstream)
	}

	// Verify tokens_per_second was set.
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	foundTPS := false
	for _, mf := range mfs {
		if mf.GetName() == "ollama_tokens_per_second" {
			foundTPS = true
			got := mf.GetMetric()[0].GetGauge().GetValue()
			want := float64(50) / 1.7 // completion_tokens / completion_time_in_seconds
			if got != want {
				t.Errorf("tokens_per_second = %f, want %f", got, want)
			}
		}
	}
	if !foundTPS {
		t.Error("ollama_tokens_per_second not found in metrics")
	}
}

func TestProxy_V1CompletionsPath_RecordsMetrics(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "mistral:7b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(reqBody)))

	resp := makeV1Resp("/v1/completions", v1UsageBody("cmpl-456", "text_completion", "mistral:7b", 5, 100, 5000, 200, 4800))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}

	defer resp.Body.Close()

	gotProxy := proxyHistSampleCount(t, reg)
	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}
	if gotUpstream != 1 {
		t.Errorf("upstream_request_duration_seconds sample count = %d, want 1", gotUpstream)
	}
}

func TestProxy_V1StreamResponse_DoesNotBreakProxy(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	gotProxy := proxyHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}

	// Streaming SSE chunk has no usage field — JSON parse should fail gracefully.
	sseBody, _ := json.Marshal(map[string]interface{}{
		"id":      "chatcmpl-123",
		"object":  "chat.completion.chunk",
		"choices": []map[string]interface{}{{"delta": map[string]string{"content": "hello"}}},
	})

	resp := makeV1Resp("/v1/chat/completions", sseBody)

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse on SSE chunk returned error: %v", err)
	}

	defer resp.Body.Close()

	gotUpstreamAfter := upstreamHistSampleCount(t, reg)
	if gotUpstreamAfter != 0 { // should remain unchanged — no usage in SSE chunks
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 0 — SSE has no usage)", gotUpstreamAfter)
	}
	gotProxyAfter := proxyHistSampleCount(t, reg)
	if gotProxyAfter != gotProxy { // should remain unchanged
		t.Errorf("proxy_request_duration_seconds sample count after SSE = %d, want %d (no change)", gotProxyAfter, gotProxy)
	}
}

func TestProxy_V1MissingModel_Fallback(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	// Request body has no "model" field.
	reqBody, _ := json.Marshal(map[string]string{"prompt": "hello"})
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	gotProxy := proxyHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}

	resp := makeV1Resp("/v1/chat/completions", v1UsageBody("chatcmpl-123", "chat.completion", "", 5, 20, 1000, 100, 900))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}

	defer resp.Body.Close()

	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotUpstream != 1 { // model falls back to "_" when request/response both lack it
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 1 — model falls back to _)", gotUpstream)
	}
	gotProxyAfter := proxyHistSampleCount(t, reg)
	if gotProxyAfter != gotProxy { // should remain unchanged after modifyResponse
		t.Errorf("proxy_request_duration_seconds count changed to %d after modifyResponse (want %d)", gotProxyAfter, gotProxy)
	}
}

func TestProxy_V1ArbitraryPath_PrefixMatch(t *testing.T) {
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "nomic-embed-text"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	// Hit an arbitrary /v1/embeddings path - should be matched by HasPrefix.
	path := "/v1/embeddings"
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, path, bytes.NewReader(reqBody)))

	gotProxy := proxyHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1 (handler should match /v1/* prefix)", gotProxy)
	}

	// Now send a v1 response with usage data via modifyResponse.
	resp := makeV1Resp(path, v1UsageBody("emb-789", "list_embeddings", "nomic-embed-text", 12, 30, 1500, 250, 1250))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}

	defer resp.Body.Close()

	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotUpstream != 1 { // modifyResponse recorded this
		t.Errorf("upstream_request_duration_seconds sample count = %d, want 1", gotUpstream)
	}

	// Verify model label is correctly extracted as "nomic-embed-text".
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	foundUpstream := false
	for _, mf := range mfs {
		if mf.GetName() == "ollama_upstream_request_duration_seconds" {
			for _, m := range mf.GetMetric() {
				labels := m.GetLabel()
				hasModel := false
				modelName := ""
				for _, l := range labels {
					if l.GetName() == "model" {
						hasModel = true
						modelName = l.GetValue()
					}
				}
				if hasModel && modelName != "nomic-embed-text" {
					t.Errorf("model label = %q, want nomic-embed-text", modelName)
				}
			}
			foundUpstream = true
		}
	}
	if !foundUpstream {
		t.Error("ollama_upstream_request_duration_seconds not found in metrics")
	}
}

func TestProxy_LogRequests_Enabled_LogsBody(t *testing.T) {
	var logBuf bytes.Buffer
	logHandler := slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug})
	slog.SetDefault(slog.New(logHandler))

	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, _ := newTestProxy(t, defaultExclude)
	proxy.logRequests = true // enable debug logging

	hdlr := proxy.instrumentedHandler(noop)

	reqBody, _ := json.Marshal(map[string]string{"model": "test-model"})
	rr := httptest.NewRecorder()
	hdlr.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(reqBody)))

	output := logBuf.String()
	if !strings.Contains(output, "proxy request body") {
		t.Error("log should contain 'proxy request body' entry")
	}
	if !strings.Contains(output, "test-model") {
		t.Errorf("log output should mention the model, got: %s", output)
	}
}

func TestProxy_LogRequests_Disabled_NoBodyLog(t *testing.T) {
	var logBuf bytes.Buffer
	logHandler := slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug})
	slog.SetDefault(slog.New(logHandler))

	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, _ := newTestProxy(t, defaultExclude)
	proxy.logRequests = false // keep disabled

	hdlr := proxy.instrumentedHandler(noop)

	reqBody, _ := json.Marshal(map[string]string{"model": "test-model"})
	rr := httptest.NewRecorder()
	hdlr.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(reqBody)))

	output := logBuf.String()
	if strings.Contains(output, "proxy request body") {
		t.Error("log should NOT contain 'proxy request body' when logRequests is false")
	}
}

func TestProxy_V1Non2xxStatus_DoesNotParseBody(t *testing.T) {
	// Non-2xx responses must not trigger JSON parsing — a 404 HTML error page
	// from an upstream proxy should not break the exporter.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	gotProxy := proxyHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}

	// Build a non-2xx response with non-JSON body (simulates HTML error page).
	htmlBody := []byte("<html><body>404 Not Found</body></html>")
	resp := &http.Response{
		Status:        "404 Not Found",
		StatusCode:    http.StatusNotFound,
		Body:          nopReadCloser{bytes.NewReader(htmlBody)},
		ContentLength: int64(len(htmlBody)),
		Request:       httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)),
	}

	err := proxy.modifyResponse(resp)
	if err != nil {
		t.Fatalf("modifyResponse on 404 returned error: %v (should be nil)", err)
	}
	resp.Body.Close()

	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotUpstream != 0 { // no metrics recorded for non-2xx
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 0 — 404 skipped)", gotUpstream)
	}
	gotProxyAfter := proxyHistSampleCount(t, reg)
	if gotProxyAfter != gotProxy { // handler count unchanged after modifyResponse
		t.Errorf("proxy_request_duration_seconds changed to %d after modifyResponse (want %d)", gotProxyAfter, gotProxy)
	}
}

func TestProxy_ModifyResponse_LogRequests_LogsResponseBody(t *testing.T) {
	var logBuf bytes.Buffer
	handler := slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug})
	slog.SetDefault(slog.New(handler))

	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, _ := newTestProxy(t, defaultExclude)
	proxy.logRequests = true

	respBody, _ := json.Marshal(map[string]interface{}{
		"model":             "test-model",
		"done":              true,
		"total_duration":    float64(1e9),
		"load_duration":     float64(5e8),
		"prompt_eval_count": 10,
		"prompt_eval_time":  float64(2e8),
		"eval_count":        50,
		"eval_time":         float64(5e8),
	})
	resp := makeV1Resp("/api/generate", respBody)

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	output := logBuf.String()
	if !strings.Contains(output, "proxy response body") {
		t.Error("log should contain 'proxy response body' entry")
	}
	if !strings.Contains(output, "/api/generate") {
		t.Errorf("log output should contain endpoint, got: %s", output)
	}
}

func v1UsageBodyPartial(model string, promptTokens, completionTokens int64,
	//nolint:unparam // totalTime param kept for future test flexibility
	totalTime, promptTime, completionTime *int64) []byte {
	usage := map[string]interface{}{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
		"total_tokens":      promptTokens + completionTokens,
	}
	if totalTime != nil {
		usage["total_time"] = float64(*totalTime)
	}
	if promptTime != nil {
		usage["prompt_time"] = float64(*promptTime)
	}
	if completionTime != nil {
		usage["completion_time"] = float64(*completionTime)
	}
	b, _ := json.Marshal(map[string]interface{}{
		"id":     "chatcmpl-partial",
		"object": "chat.completion",
		"model":  model,
		"usage":  usage,
	})
	return b
}

// histCounterValue sums the CounterValue across all label combinations for a
// counter metric family gathered from reg.
func histCounterValue(t *testing.T, reg *prometheus.Registry, name string) uint64 {
	t.Helper()
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs {
		if mf.GetName() == name && mf.GetType() == io_prometheus_client.MetricType_COUNTER {
			var total float64
			for _, m := range mf.GetMetric() {
				total += m.GetCounter().GetValue()
			}
			return uint64(total)
		}
	}
	return 0
}

func TestProxy_V1ChatCompletionPath_MissingTimingFields_RecordsTokenCounts(t *testing.T) {
	// When Ollama omits timing fields from the /v1/* response, token counts
	// should still be recorded and diagnostic logs emitted.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}

	var logBuf bytes.Buffer
	logHandler := slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug})
	slog.SetDefault(slog.New(logHandler))

	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	gotProxy := proxyHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}

	resp := makeV1Resp("/v1/chat/completions", v1UsageBodyPartial("llama3:8b", 50, 200, nil, nil, nil))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotUpstream != 0 {
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 0 — total_time omitted)", gotUpstream)
	}

	gotRequestsTotal := histCounterValue(t, reg, "ollama_requests_total")
	if gotRequestsTotal != 1 {
		t.Errorf("requests_total = %d, want 1", gotRequestsTotal)
	}

	output := logBuf.String()
	for _, field := range []string{"total_time", "prompt_time", "completion_time"} {
		if !strings.Contains(output, field) {
			t.Errorf("diagnostic log should mention '%s' omission, got:\n%s", field, output)
		}
	}
}

func TestProxy_V1ChatCompletionPath_PartialTimingFields_RecordsAvailableMetrics(t *testing.T) {
	// When Ollama sends only some timing fields, those metrics should record
	// while the others are skipped with a diagnostic log.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}

	var logBuf bytes.Buffer
	logHandler := slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug})
	slog.SetDefault(slog.New(logHandler))

	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	completionTime := int64(1500) // only completion_time present
	resp := makeV1Resp("/v1/chat/completions", v1UsageBodyPartial("llama3:8b", 50, 200, nil, nil, &completionTime))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	gotUpstream := upstreamHistSampleCount(t, reg)
	if gotUpstream != 0 {
		t.Errorf("upstream_request_duration_seconds sample count = %d (want 0 — total_time omitted)", gotUpstream)
	}

	// Verify tokens_per_second was set (completion_tokens=200, completion_time=1.5s)
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	foundTPS := false
	for _, mf := range mfs {
		if mf.GetName() == "ollama_tokens_per_second" {
			got := mf.GetMetric()[0].GetGauge().GetValue()
			want := float64(200) / 1.5
			if got != want {
				t.Errorf("tokens_per_second = %f, want %f", got, want)
			}
			foundTPS = true
		}
	}
	if !foundTPS {
		t.Error("ollama_tokens_per_second not found in metrics")
	}

	output := logBuf.String()
	// Should log that total_time and prompt_time are missing
	for _, field := range []string{"total_time", "prompt_time"} {
		if !strings.Contains(output, field) {
			t.Errorf("diagnostic log should mention '%s' omission, got:\n%s", field, output)
		}
	}
}

func TestProxy_V1CompletionsPath_EmptyUsage_SkipsGracefully(t *testing.T) {
	// A response with an empty usage object (no tokens, no timing) should not
	// record any per-request metrics but must not panic or return an error.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}

	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(reqBody)))

	gotProxy := proxyHistSampleCount(t, reg)
	if gotProxy != 1 {
		t.Errorf("proxy_request_duration_seconds sample count = %d, want 1", gotProxy)
	}

	// Build a response with an empty usage object.
	emptyUsageBody, _ := json.Marshal(map[string]interface{}{
		"id":      "cmpl-empty-usage",
		"object":  "text_completion",
		"model":   "llama3:8b",
		"choices": []map[string]string{{"text": "hello world"}},
		"usage":   map[string]interface{}{},
	})

	resp := makeV1Resp("/v1/completions", emptyUsageBody)

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse returned error (should be nil): %v", err)
	}
	defer resp.Body.Close()

	// RequestsTotal should NOT increment because there are no tokens and no timing data —
	// nothing meaningful to record for a response that didn't produce any usage.
	gotRequestsTotal := histCounterValue(t, reg, "ollama_requests_total")
	if gotRequestsTotal != 0 {
		t.Errorf("requests_total = %d (want 0 — no usage tokens or timing data)", gotRequestsTotal)
	}

	// No derived gauges should be present.
	for _, name := range []string{"ollama_tokens_per_second", "ollama_prompt_tokens_per_second"} {
		mfs, err := reg.Gather()
		if err != nil {
			t.Fatalf("gather: %v", err)
		}
		for _, mf := range mfs {
			if mf.GetName() == name && len(mf.GetMetric()) > 0 {
				t.Errorf("%s should not have any metrics, got %d metric(s)", name, len(mf.GetMetric()))
			}
		}
	}
}

func TestProxy_V1ChatCompletionPath_GaugeMetrics_RecordedWithPartialTiming(t *testing.T) {
	// When timing data arrives partially, gauges should still record for the
	// fields that are available. Upstream duration records 0 when total_time is missing.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}

	var logBuf bytes.Buffer
	logHandler := slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug})
	slog.SetDefault(slog.New(logHandler))

	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "mistral:7b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	promptTime := int64(200)
	resp := makeV1Resp("/v1/chat/completions", v1UsageBodyPartial("mistral:7b", 100, 500, nil, &promptTime, nil))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	gotRequestsTotal := histCounterValue(t, reg, "ollama_requests_total")
	if gotRequestsTotal != 1 {
		t.Errorf("requests_total = %d (want 1)", gotRequestsTotal)
	}

	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs {
		switch mf.GetName() {
		case "ollama_prompt_tokens_per_second":
			got := mf.GetMetric()[0].GetGauge().GetValue()
			want := float64(100) / 0.2
			if got != want {
				t.Errorf("prompt_tokens_per_second = %f, want %f", got, want)
			}
		case "ollama_upstream_request_duration_seconds":
			got := mf.GetMetric()[0].GetHistogram().GetSampleSum()
			if got != 0 {
				t.Errorf("upstream duration sum = %f (want 0 — total_time omitted)", got)
			}
		}
	}

	output := logBuf.String()
	for _, field := range []string{"total_time", "completion_time"} {
		if !strings.Contains(output, field) {
			t.Errorf("diagnostic log should mention '%s' omission, got:\n%s", field, output)
		}
	}
}

// natResponseBody constructs a JSON byte slice for a native /api/generate or /api/chat done-response.
func natResponseBody(model string, promptTokens, completionTokens int64,
	totalDuration, loadDuration, promptEvalDuration float64) []byte {
	return []byte(`{"done":true,"eval_count":` +
		fmt.Sprintf("%d", completionTokens) + `,"eval_duration":` +
		fmt.Sprintf("%d", int64(500_000_000)) + `,"load_duration":` +
		fmt.Sprintf("%d", int64(loadDuration)) + `,"model":"` + model + `","prompt_eval_count":` +
		fmt.Sprintf("%d", promptTokens) + `,"prompt_eval_duration":` +
		fmt.Sprintf("%d", int64(promptEvalDuration)) + `,"total_duration":` + fmt.Sprintf("%d", int64(totalDuration)) + `}`)
}

func TestProxy_PromptCompletionTokenCountersFromNativePath(t *testing.T) {
	// Token counters should be recorded when parsing native /api/generate responses.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	respBody := natResponseBody("llama3:8b", 100, 500, 2e9, 500_000_000, 100_000_000)
	resp := makeV1Resp("/api/generate", respBody)

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	// Verify prompt_tokens_total was recorded.
	gotPrompt := testutil.ToFloat64(proxy.metrics.PromptTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotPrompt != 100 {
		t.Errorf("prompt_tokens_total = %f, want 100", gotPrompt)
	}

	// Verify completion_tokens_total was recorded.
	gotCompletion := testutil.ToFloat64(proxy.metrics.CompletionTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotCompletion != 500 {
		t.Errorf("completion_tokens_total = %f, want 500", gotCompletion)
	}

	// Both gauges should be present.
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	foundPrompt, foundCompletion := false, false
	for _, mf := range mfs {
		switch mf.GetName() {
		case "ollama_prompt_tokens_total":
			foundPrompt = true
		case "ollama_completion_tokens_total":
			foundCompletion = true
		}
	}
	if !foundPrompt {
		t.Error("ollama_prompt_tokens_total not found in metrics")
	}
	if !foundCompletion {
		t.Error("ollama_completion_tokens_total not found in metrics")
	}
}

func TestProxy_TokenCountersFromOpenAIPath(t *testing.T) {
	// Token counters should be recorded when parsing OpenAI /v1/* responses.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "mistral:7b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	resp := makeV1Resp("/v1/chat/completions", v1UsageBody("chatcmpl-789", "chat.completion", "mistral:7b", 250, 1000, 3000, 400, 2600))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	// Verify prompt_tokens_total was recorded.
	gotPrompt := testutil.ToFloat64(proxy.metrics.PromptTokensTotal.WithLabelValues("mistral:7b", "llama", "q4_k_m"))
	if gotPrompt != 250 {
		t.Errorf("prompt_tokens_total = %f, want 250", gotPrompt)
	}

	// Verify completion_tokens_total was recorded.
	gotCompletion := testutil.ToFloat64(proxy.metrics.CompletionTokensTotal.WithLabelValues("mistral:7b", "llama", "q4_k_m"))
	if gotCompletion != 1000 {
		t.Errorf("completion_tokens_total = %f, want 1000", gotCompletion)
	}

	// Both metrics families should be present.
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	foundPrompt, foundCompletion := false, false
	for _, mf := range mfs {
		switch mf.GetName() {
		case "ollama_prompt_tokens_total":
			foundPrompt = true
		case "ollama_completion_tokens_total":
			foundCompletion = true
		}
	}
	if !foundPrompt {
		t.Error("ollama_prompt_tokens_total not found in metrics")
	}
	if !foundCompletion {
		t.Error("ollama_completion_tokens_total not found in metrics")
	}
}

func TestProxy_TokenCounters_ZeroUsage_Skips(t *testing.T) {
	// When a response has zero tokens and no timing data, token counters should NOT be recorded.
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, _ := newTestProxy(t, defaultExclude)

	reqBody, _ := json.Marshal(map[string]string{"model": "llama3:8b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody)))

	// Response with zero tokens and no timing fields.
	resp := makeV1Resp("/v1/chat/completions", v1UsageBodyPartial("llama3:8b", 0, 0, nil, nil, nil))

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	// Token counters should remain at zero.
	gotPrompt := testutil.ToFloat64(proxy.metrics.PromptTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotPrompt != 0 {
		t.Errorf("prompt_tokens_total = %f, want 0 (zero usage should skip)", gotPrompt)
	}

	gotCompletion := testutil.ToFloat64(proxy.metrics.CompletionTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotCompletion != 0 {
		t.Errorf("completion_tokens_total = %f, want 0 (zero usage should skip)", gotCompletion)
	}

	// The metric families are always registered — verify specific labels are zero.
	gotPrompt = testutil.ToFloat64(proxy.metrics.PromptTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotPrompt != 0 {
		t.Errorf("prompt_tokens_total = %f, want 0 for zero-usage response", gotPrompt)
	}

	gotCompletion = testutil.ToFloat64(proxy.metrics.CompletionTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotCompletion != 0 {
		t.Errorf("completion_tokens_total = %f, want 0 for zero-usage response", gotCompletion)
	}
}

func TestProxy_V1ChatCompletionPath_ProxyElapsedFallback_TPSRecords(t *testing.T) {
	// When Ollama's /v1/chat/completions response has tokens but no timing fields,
	// TokensPerSecond should be computed using proxy-elapsed wall-clock time.
	showSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/show" {
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama", QuantizationLevel: "Q4_K_M"},
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer showSrv.Close()

	reg := prometheus.NewRegistry()
	m := metrics.New(reg)
	mc := NewModelCache(ollama.NewClient(showSrv.URL, false))

	proxy := &Proxy{
		cfg:     &config.Config{},
		metrics: m,
		mc:      mc,
	}

	resp := makeV1Resp("/v1/chat/completions", v1UsageBodyPartial("llama3:8b", 50, 200, nil, nil, nil))

	// Simulate proxy-elapsed by attaching the timer cookie to resp.Request (mimics
	// what the RoundTripper does when a real request round-trips through Ollama).
	startMs := time.Now().UnixMilli() - 3 // pretend 3 milliseconds ago (UnixMilli is ms already)
	resp.Request.AddCookie(&http.Cookie{
		Name:  "X-Exporter-Timer",
		Value: fmt.Sprint(startMs),
	})

	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()

	// Verify that OpenAITiming.ProxyElapsedMs is non-zero.
	if resp.Request != nil {
		for _, c := range resp.Request.Cookies() {
			t.Logf("Cookie before modifyResponse: %s=%s", c.Name, c.Value)
		}
	}

	// TPS = completion_tokens / proxy_elapsed_seconds = 200 / 0.003 ≈ 66,667
	gotTPS := testutil.ToFloat64(m.TokensPerSecond.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	wantTPS := float64(200) / 0.003
	if gotTPS == 0 {
		// Debug: dump all metrics to see what was actually recorded.
		t.Log("=== dumping all metrics ===")
		mfs, _ := reg.Gather()
		for _, mf := range mfs {
			t.Logf("--- metric family: %s (type: %v) ---", mf.GetName(), mf.GetType())
			for _, m := range mf.GetMetric() {
				labels := make([]string, 0, len(m.GetLabel()))
				for _, l := range m.GetLabel() {
					labels = append(labels, fmt.Sprintf("%s=%s", l.GetName(), l.GetValue()))
				}
				t.Logf("  metric: %s  labels=[%s] value=%f", mf.GetName(), strings.Join(labels, ", "), getMetricValue(m))
			}
		}
		t.Log("=== end dump ===")
		// Check if response has the cookie after modifyResponse.
		if resp.Request != nil {
			for _, c := range resp.Request.Cookies() {
				t.Logf("cookie after modifyResponse: name=%s value=%s", c.Name, c.Value)
			}
		}
		t.Fatalf("tokens_per_second = 0 (should have used proxy-elapsed)")
	}
	// Allow ±50% tolerance since proxy-elapsed includes HTTP round-trip overhead.
	gotTPS = testutil.ToFloat64(m.TokensPerSecond.WithLabelValues("llama3:8b", "llama", "q4_k_m"))
	if gotTPS < wantTPS*0.5 || gotTPS > wantTPS*1.5 {
		t.Errorf("tokens_per_second = %f, want ~%f (±50%%)", gotTPS, wantTPS)
	}

	// Verify requests_total was recorded (RequestsTotal is a CounterVec).
	got := testutil.ToFloat64(m.RequestsTotal.WithLabelValues("llama3:8b", "llama", "q4_k_m", "/v1/chat/completions"))
	if got < 1 {
		t.Errorf("requests_total = %f (want >= 1 -- proxy-elapsed fallback should always record)", got)
	}

	// Upstream duration should use proxy-elapsed (≈3 seconds), not zero.
	mfs2, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs2 {
		if mf.GetName() == "ollama_upstream_request_duration_seconds" {
			sum := mf.GetMetric()[0].GetHistogram().GetSampleSum()
			if sum < 0.001 || sum > 0.01 { // should be ≈0.003 seconds from proxy-elapsed
				t.Errorf("upstream duration sum = %f (want ~0.003)", sum)
			}
		}
	}
}

// makeMsgResponseBody builds a /v1/messages-style JSON body with the given fields.
func makeMsgResponseBody(inputTokens, completionTokens int64, extraUsage ...map[string]interface{}) []byte {
	usage := map[string]interface{}{
		"input_tokens":  inputTokens,
		"output_tokens": completionTokens,
	}
	if len(extraUsage) > 0 {
		for k, v := range extraUsage[0] {
			usage[k] = v
		}
	}
	body, _ := json.Marshal(map[string]interface{}{
		"id":          "msg_test",
		"type":        "message",
		"role":        "assistant",
		"model":       "qwen3.6:35b",
		"stop_reason": "end_turn",
		"usage":       usage,
	})
	return body
}

// newManualProxy builds a Proxy with the given model cache and exclude paths (as map).
func newManualProxy(mc *ModelCache, excluded map[string]struct{}) *Proxy {
	p := &Proxy{
		cfg:          &config.Config{},
		metrics:      metrics.New(prometheus.NewRegistry()),
		mc:           mc,
		excludePaths: excluded,
	}
	return p
}

func TestProxy_V1MessagesPath_ExtractsTokenFallbacks(t *testing.T) {
	inputTokens, completionTokens := int64(34558), int64(387)
	msgBody := makeMsgResponseBody(inputTokens, completionTokens)
	resp := makeV1Resp("/v1/messages", msgBody)
	defaultExclude := []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"}
	proxy, reg := newTestProxy(t, defaultExclude)
	_, _, parsed := proxy.parseOpenAI(msgBody, resp)
	if parsed.PromptTokens != inputTokens {
		t.Errorf("prompt_tokens = %d, want %d (input_tokens fallback)", parsed.PromptTokens, inputTokens)
	}
	if parsed.CompletionTokens != completionTokens {
		t.Errorf("completion_tokens = %d, want %d (output_tokens fallback)", parsed.CompletionTokens, completionTokens)
	}
	reqBody, _ := json.Marshal(map[string]string{"model": "qwen3.6:35b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(reqBody)))
	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	var foundPrompt, foundCompletion bool
	for _, mf := range mfs {
		for _, metric := range mf.GetMetric() {
			labels := make(map[string]string)
			for _, l := range metric.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if mf.GetName() == "ollama_prompt_tokens_total" && labels["model"] == "qwen3.6:35b" {
				got := getMetricValue(metric)
				if got != float64(inputTokens) {
					t.Errorf("prompt_tokens_total = %f, want %d", got, inputTokens)
				}
				foundPrompt = true
			}
			if mf.GetName() == "ollama_completion_tokens_total" && labels["model"] == "qwen3.6:35b" {
				got := getMetricValue(metric)
				if got != float64(completionTokens) {
					t.Errorf("completion_tokens_total = %f, want %d", got, completionTokens)
				}
				foundCompletion = true
			}
		}
	}
	if !foundPrompt {
		t.Error("ollama_prompt_tokens_total not recorded for /v1/messages response")
	}
	if !foundCompletion {
		t.Error("ollama_completion_tokens_total not recorded for /v1/messages response")
	}
}

func TestProxy_MessagesPath_ProxyElapsedDerivesTiming(t *testing.T) {
	showSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/show" {
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "qwen3_6", QuantizationLevel: "Q4_K_M"},
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer showSrv.Close()
	reg := prometheus.NewRegistry()
	m := metrics.New(reg)
	mc := NewModelCache(ollama.NewClient(showSrv.URL, false))
	inputTokens, completionTokens := int64(100), int64(200)
	proxyElapsedMs := int64(3000)
	msgBody := makeMsgResponseBody(inputTokens, completionTokens)
	resp := makeV1Resp("/v1/messages", msgBody)
	resp.Request.AddCookie(&http.Cookie{
		Name:  proxyTimerCookie,
		Value: fmt.Sprintf("%d", time.Now().Add(-time.Duration(proxyElapsedMs)*time.Millisecond).UnixMilli()),
	})
	excluded := make(map[string]struct{})
	for _, p := range []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"} {
		excluded[p] = struct{}{}
	}
	proxy := newManualProxy(mc, excluded)
	proxy.metrics = m
	_, _, parsed := proxy.parseOpenAI(msgBody, resp)
	if parsed.OpenAITiming.TotalTime == 0 {
		t.Error("total_time = 0, want proxy-elapsed derivation")
	}
	if parsed.OpenAITiming.TotalTime != proxyElapsedMs {
		t.Errorf("total_time = %d ms, want %d ms (proxy-elapsed)", parsed.OpenAITiming.TotalTime, proxyElapsedMs)
	}
	wantPromptTime := int64(1) * proxyElapsedMs / 3
	if parsed.OpenAITiming.PromptTime <= 0 {
		t.Error("prompt_time = 0, want derived from proxy-elapsed")
	} else if parsed.OpenAITiming.PromptTime < wantPromptTime*9/10 || parsed.OpenAITiming.PromptTime > wantPromptTime*11/10 {
		t.Errorf("prompt_time = %d ms, want ~%d ms (±10%%)", parsed.OpenAITiming.PromptTime, wantPromptTime)
	}
	wantCompletionTime := proxyElapsedMs - parsed.OpenAITiming.PromptTime
	if parsed.OpenAITiming.CompletionTime <= 0 {
		t.Error("completion_time = 0, want derived from proxy-elapsed")
	} else if parsed.OpenAITiming.CompletionTime < wantCompletionTime*9/10 || parsed.OpenAITiming.CompletionTime > wantCompletionTime*11/10 {
		t.Errorf("completion_time = %d ms, want ~%d ms (±10%%)", parsed.OpenAITiming.CompletionTime, wantCompletionTime)
	}
	reqBody, _ := json.Marshal(map[string]string{"model": "qwen3.6:35b"})
	handler := proxy.instrumentedHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(reqBody)))
	if err := proxy.modifyResponse(resp); err != nil {
		t.Fatalf("modifyResponse: %v", err)
	}
	defer resp.Body.Close()
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs {
		if mf.GetName() == "ollama_upstream_request_duration_seconds" && len(mf.GetMetric()) > 0 {
			sum := mf.GetMetric()[0].GetHistogram().GetSampleSum()
			wantSec := float64(proxyElapsedMs) / 1e3
			if sum < wantSec*0.5 || sum > wantSec*1.5 {
				t.Errorf("upstream_request_duration_seconds sample_sum = %f, want ~%f (proxy-elapsed)", sum, wantSec)
			}
		}
	}
}

func TestProxy_MessagesPath_PartialTimingCompletionMissing(t *testing.T) {
	inputTokens, completionTokens := int64(50), int64(100)
	proxyElapsedMs := int64(3000)
	msgBody := makeMsgResponseBody(inputTokens, completionTokens, map[string]interface{}{
		"prompt_time": float64(1500),
	})
	resp := makeV1Resp("/v1/messages", msgBody)
	defer resp.Body.Close()
	resp.Request.AddCookie(&http.Cookie{
		Name:  proxyTimerCookie,
		Value: fmt.Sprintf("%d", time.Now().Add(-time.Duration(proxyElapsedMs)*time.Millisecond).UnixMilli()),
	})
	excluded := make(map[string]struct{})
	for _, p := range []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"} {
		excluded[p] = struct{}{}
	}
	showSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.NotFound(w, r)
	}))
	defer showSrv.Close()
	proxy := newManualProxy(NewModelCache(ollama.NewClient(showSrv.URL, false)), excluded)
	_, _, parsed := proxy.parseOpenAI(msgBody, resp)
	if parsed.OpenAITiming.TotalTime == 0 {
		t.Error("total_time = 0, want proxy-elapsed derivation")
	}
	if parsed.OpenAITiming.PromptTime != 1500 {
		t.Errorf("prompt_time = %d, want 1500 (upstream)", parsed.OpenAITiming.PromptTime)
	}
	wantCompletionTime := proxyElapsedMs - 1500
	if diff := parsed.OpenAITiming.CompletionTime - wantCompletionTime; diff < -2 || diff > 2 {
		t.Errorf("completion_time = %d, want ~%d (proxy_elapsed - prompt_time ±2ms tolerance for clock drift)", parsed.OpenAITiming.CompletionTime, wantCompletionTime)
	}
}

func TestProxy_MessagesPath_PartialTimingPromptMissing(t *testing.T) {
	inputTokens, completionTokens := int64(50), int64(100)
	proxyElapsedMs := int64(3000)
	msgBodyWithTiming, _ := json.Marshal(map[string]interface{}{
		"id":          "msg_test",
		"type":        "message",
		"role":        "assistant",
		"model":       "qwen3.6:35b",
		"stop_reason": "end_turn",
		"usage": map[string]interface{}{
			"input_tokens":    inputTokens,
			"output_tokens":   completionTokens,
			"completion_time": float64(1000),
		},
	})
	resp := makeV1Resp("/v1/messages", msgBodyWithTiming)
	defer resp.Body.Close()
	resp.Request.AddCookie(&http.Cookie{
		Name:  proxyTimerCookie,
		Value: fmt.Sprintf("%d", time.Now().Add(-time.Duration(proxyElapsedMs)*time.Millisecond).UnixMilli()),
	})
	excluded := make(map[string]struct{})
	for _, p := range []string{"/", "/api/ps", "/api/tags", "/api/show", "/api/version"} {
		excluded[p] = struct{}{}
	}
	showSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.NotFound(w, r)
	}))
	defer showSrv.Close()
	proxy := newManualProxy(NewModelCache(ollama.NewClient(showSrv.URL, false)), excluded)
	_, _, parsed := proxy.parseOpenAI(msgBodyWithTiming, resp)
	if parsed.OpenAITiming.CompletionTime != 1000 {
		t.Errorf("completion_time = %d, want 1000 (upstream)", parsed.OpenAITiming.CompletionTime)
	}
	wantPromptTime := proxyElapsedMs - 1000
	if parsed.OpenAITiming.PromptTime < wantPromptTime*9/10 || parsed.OpenAITiming.PromptTime > wantPromptTime*11/10 {
		t.Errorf("prompt_time = %d, want ~%d (proxy_elapsed - completion_time)", parsed.OpenAITiming.PromptTime, wantPromptTime)
	}
}
