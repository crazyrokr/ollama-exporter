package collector

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/crazyrokr/ollama-exporter/internal/config"
	"github.com/crazyrokr/ollama-exporter/internal/metrics"
	"github.com/crazyrokr/ollama-exporter/internal/ollama"
)

// proxyTimerCookie is the cookie name used to pass request start timestamp
// through the reverse proxy round-trip.
const proxyTimerCookie = "X-Exporter-Timer"

// proxyTimerRoundTripper captures the request timestamp and attaches it to resp.Request
// so that modifyResponse can read it as a fallback duration when Ollama omits timing fields.
type proxyTimerRoundTripper struct{}

func (t *proxyTimerRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	start := time.Now().UnixMilli()
	req.AddCookie(&http.Cookie{
		Name:     proxyTimerCookie,
		Value:    fmt.Sprint(start),
		Path:     "/",
		HttpOnly: false,
	})

	resp, err := http.DefaultTransport.RoundTrip(req)
	if err != nil {
		return nil, err
	}

	// Attach the start timestamp directly to resp.Request.Cookies so modifyResponse
	// can read it. This avoids relying on Ollama echoing any headers back — Go's
	// reverse proxy already preserves resp.Request from the original outgoing request.
	resp.Request.AddCookie(&http.Cookie{
		Name:     proxyTimerCookie,
		Value:    fmt.Sprint(start),
		Path:     "/",
		HttpOnly: false,
	})

	return resp, nil
}

// proxyElapsedMs reads the X-Exporter-Timer cookie from a response's Request
// and returns the elapsed wall-clock milliseconds between request dispatch and response receipt.
func proxyElapsedMs(resp *http.Response) int64 {
	if resp == nil || resp.Request == nil {
		return 0
	}

	for _, c := range resp.Request.Cookies() {
		if c.Name == proxyTimerCookie && c.Value != "" {
			start, err := strconv.ParseInt(c.Value, 10, 64)
			if err != nil {
				return 0
			}
			return time.Now().UnixMilli() - start
		}
	}

	return 0
}

// Proxy is a transparent HTTP reverse proxy that intercepts Ollama API
// traffic and extracts per-request inference metrics from response bodies.
type Proxy struct {
	cfg          *config.Config
	metrics      *metrics.Metrics
	mc           *ModelCache
	server       *http.Server
	excludePaths map[string]struct{}
	logRequests  bool // from cfg.Debug.LogRequests
}

// NewProxy constructs a Proxy. It pre-builds an O(1) lookup set from
// cfg.Proxy.ExcludePaths so the hot path in the request handler is fast.
func NewProxy(cfg *config.Config, _ *ollama.Client, m *metrics.Metrics, mc *ModelCache) *Proxy {
	excluded := make(map[string]struct{}, len(cfg.Proxy.ExcludePaths))
	for _, p := range cfg.Proxy.ExcludePaths {
		excluded[p] = struct{}{}
	}
	return &Proxy{
		cfg:          cfg,
		metrics:      m,
		mc:           mc,
		excludePaths: excluded,
		logRequests:  cfg.Debug.LogRequests,
	}
}

// Start runs the proxy HTTP server until ctx is cancelled.
func (p *Proxy) Start(ctx context.Context) error {
	target, err := url.Parse(p.cfg.OllamaURL)
	if err != nil {
		return err
	}

	// Wire our custom RoundTripper so outgoing requests carry a timer stamp
	// that comes back in response cookies for downstream timing fallback.
	rp := httputil.NewSingleHostReverseProxy(target)
	rp.Transport = &proxyTimerRoundTripper{}
	rp.ModifyResponse = p.modifyResponse

	mux := http.NewServeMux()
	mux.Handle("/", p.instrumentedHandler(rp))

	p.server = &http.Server{
		Addr:              p.cfg.Proxy.ListenAddr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() { //nolint:gosec // G118: shutdown ctx must outlive the already-cancelled parent; using parent ctx would make Shutdown return immediately
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := p.server.Shutdown(shutCtx); err != nil {
			slog.Error("proxy shutdown", "err", err)
		}
	}()

	slog.Info("proxy listening", "addr", p.cfg.Proxy.ListenAddr, "upstream", p.cfg.OllamaURL)
	if err := p.server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		return err
	}
	return nil
}

// instrumentedHandler wraps the reverse proxy to track in-flight requests
// and end-to-end latency before the response body is inspected.
// Requests whose path appears in p.excludePaths are proxied normally but
// generate no Prometheus observations, preventing internal polling calls
// from polluting inference histograms.
func (p *Proxy) instrumentedHandler(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		model := r.URL.Query().Get("model")
		endpoint := r.URL.Path

		if r.Method == http.MethodPost &&
			(endpoint == "/api/generate" || endpoint == "/api/chat" || strings.HasPrefix(endpoint, "/v1/")) &&
			r.Body != nil {
			bodyBytes, err := io.ReadAll(r.Body)
			if err != nil {
				slog.Debug("proxy: failed to read request body", "err", err)
			} else if len(bodyBytes) > 0 {
				r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
				r.ContentLength = int64(len(bodyBytes))

				if p.logRequests {
					slog.Debug("proxy request body", //nolint:gosec // G706: Ollama always returns JSON, never user-controlled input — safe for logging
						"method", r.Method, "endpoint", endpoint, "body_size", len(bodyBytes), "body", config.TruncateBody(bodyBytes))
				}

				var req struct {
					Model string `json:"model"`
				}
				if json.Unmarshal(bodyBytes, &req) == nil && req.Model != "" {
					model = req.Model
				}
			}
		}

		_, excluded := p.excludePaths[endpoint]
		if excluded {
			next.ServeHTTP(w, r)
			return
		}

		p.metrics.RequestsInFlight.WithLabelValues(model, endpoint).Inc()
		defer p.metrics.RequestsInFlight.WithLabelValues(model, endpoint).Dec()

		start := time.Now()

		next.ServeHTTP(w, r)

		info := p.mc.Get(context.Background(), model)
		p.metrics.ProxyRequestDurationSeconds.
			WithLabelValues(model, info.Family, info.Quant, endpoint).
			Observe(time.Since(start).Seconds())
	})
}

// inferenceRequest holds the parsed timing fields extracted from an upstream response.
type inferenceRequest struct {
	DurationSeconds  float64
	LoadDuration     float64
	PromptDuration   float64
	EvalDuration     float64
	PromptEvalNs     int64 // nanoseconds for KV cache pressure derivation
	PromptTokens     int64
	CompletionTokens int64

	// OpenAITiming is populated only for /v1/* paths. All fields are in
	// milliseconds — zero means the upstream omitted that field from the response.
	OpenAITiming struct {
		TotalTime      int64
		PromptTime     int64
		CompletionTime int64
		ProxyElapsedMs int64 // proxy wall-clock elapsed ms as fallback for upstream-omitted fields
	}
}

// modifyResponse intercepts the upstream response, reads Ollama's timing
// fields from the JSON body, records histogram observations, then restores
// the body so the downstream client receives an unmodified response.
func (p *Proxy) modifyResponse(resp *http.Response) error {
	if resp.Request.Method != http.MethodPost {
		return nil
	}
	path := resp.Request.URL.Path
	if (path != "/api/generate" && path != "/api/chat" && !strings.HasPrefix(path, "/v1/")) || resp.Body == nil {
		return nil
	}

	body, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		return err
	}

	// Always restore body and fix framing headers so the downstream client
	// receives correct Content-Length regardless of whether the upstream used
	// chunked transfer encoding or a fixed content-length.
	resp.Body = io.NopCloser(bytes.NewReader(body))
	resp.ContentLength = int64(len(body))
	resp.TransferEncoding = nil // clear chunked encoding if set

	// Always log non-2xx responses so upstream errors are visible in the logs
	// even when debug-level request logging is disabled.
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		slog.Info("proxy: skipping instrumentation — non-2xx response",
			"endpoint", path, "status", resp.StatusCode, "body", config.TruncateBody(body))
		return nil
	}

	if p.logRequests {
		slog.Debug("proxy response body", "endpoint", path, "status", resp.StatusCode, "body_size", len(body), "body", config.TruncateBody(body))
	}

	var parsed inferenceRequest
	var model string
	var info ModelInfo

	switch {
	case path == "/api/generate" || path == "/api/chat":
		model, info, parsed, err = p.parseNative(body)
	case strings.HasPrefix(path, "/v1/"):
		model, info, parsed = p.parseOpenAI(body, resp)
	default:
		return nil // no instrumentation for this endpoint
	}

	if err != nil {
		slog.Debug("proxy: failed to parse response body", "path", path, "err", err)
		return nil
	}
	// Record raw token counters for usage accounting.
	if parsed.PromptTokens > 0 {
		p.metrics.PromptTokensTotal.WithLabelValues(model, info.Family, info.Quant).Add(float64(parsed.PromptTokens))
	}
	if parsed.CompletionTokens > 0 {
		p.metrics.CompletionTokensTotal.WithLabelValues(model, info.Family, info.Quant).Add(float64(parsed.CompletionTokens))
	}

	if parsed.CompletionTokens == 0 && parsed.PromptTokens == 0 &&
		parsed.OpenAITiming.TotalTime == 0 && parsed.OpenAITiming.PromptTime == 0 && parsed.OpenAITiming.CompletionTime == 0 {
		// No usage tokens and no timing data — nothing meaningful to record.
		return nil
	}

	modelLabels := make([]string, 0, 4)
	modelLabels = append(modelLabels, model, info.Family, info.Quant)
	endpointLabels := append(modelLabels, path)

	// Derive per-field timing from upstream; fall back to proxy-elapsed when omitted.
	upstreamTotal := float64(parsed.OpenAITiming.TotalTime) / 1e3
	promptMs := float64(parsed.OpenAITiming.PromptTime)
	completionMs := float64(parsed.OpenAITiming.CompletionTime)

	if upstreamTotal > 0 {
		p.metrics.UpstreamRequestDurationSeconds.WithLabelValues(endpointLabels...).Observe(parsed.DurationSeconds)
	} else if parsed.OpenAITiming.ProxyElapsedMs > 0 {
		slog.Debug("proxy: upstream omitted total_time; using proxy-elapsed", "path", path, "model", model, "elapsed_ms", parsed.OpenAITiming.ProxyElapsedMs)
		p.metrics.UpstreamRequestDurationSeconds.WithLabelValues(endpointLabels...).Observe(float64(parsed.OpenAITiming.ProxyElapsedMs) / 1e3)
	} else {
		slog.Debug("proxy: upstream omitted total_time", "path", path, "model", model)
	}
	if parsed.LoadDuration > 0 {
		p.metrics.LoadDuration.WithLabelValues(modelLabels...).Observe(parsed.LoadDuration)
		p.metrics.ModelLoadDurationSeconds.WithLabelValues(model).Observe(parsed.LoadDuration)
	}

	var usePromptSec = promptMs / 1e3 // v1 fallback in seconds; overwritten by native API below
	if parsed.PromptDuration > 0 {
		p.metrics.PromptEvalDuration.WithLabelValues(modelLabels...).Observe(parsed.PromptDuration)
		usePromptSec = parsed.PromptDuration
	} else if parsed.PromptTokens > 0 && parsed.OpenAITiming.ProxyElapsedMs > 0 {
		usePromptSec = float64(parsed.OpenAITiming.ProxyElapsedMs) / 1e3
		slog.Debug("proxy: upstream omitted prompt_time; using proxy-elapsed", "path", path, "model", model, "prompt_tokens", parsed.PromptTokens)
	} else if parsed.PromptTokens > 0 && parsed.OpenAITiming.TotalTime == 0 {
		slog.Debug("proxy: upstream omitted prompt_time", "path", path, "model", model)
	}

	var useCompletionSec = completionMs / 1e3 // v1 fallback in seconds; overwritten by native API below
	if parsed.EvalDuration > 0 {
		p.metrics.EvalDuration.WithLabelValues(modelLabels...).Observe(parsed.EvalDuration)
		useCompletionSec = parsed.EvalDuration
	} else if parsed.CompletionTokens > 0 && parsed.OpenAITiming.ProxyElapsedMs > 0 {
		useCompletionSec = float64(parsed.OpenAITiming.ProxyElapsedMs) / 1e3
		slog.Debug("proxy: upstream omitted completion_time; using proxy-elapsed", "path", path, "model", model, "completion_tokens", parsed.CompletionTokens)
	} else if parsed.CompletionTokens > 0 && parsed.OpenAITiming.TotalTime == 0 {
		slog.Debug("proxy: upstream omitted completion_time", "path", path, "model", model)
	}

	if parsed.PromptTokens > 0 && usePromptSec > 0 {
		p.metrics.PromptTokensPerSec.
			WithLabelValues(modelLabels...).Set(float64(parsed.PromptTokens) / usePromptSec)
	} else if parsed.PromptTokens > 0 && parsed.PromptDuration == 0 {
		slog.Debug("proxy: prompt_tokens present but prompt_time missing", "path", path, "model", model, "prompt_tokens", parsed.PromptTokens)
	}

	if parsed.CompletionTokens > 0 && useCompletionSec > 0 {
		p.metrics.TokensPerSecond.
			WithLabelValues(modelLabels...).Set(float64(parsed.CompletionTokens) / useCompletionSec)
	} else if parsed.CompletionTokens > 0 && parsed.EvalDuration == 0 {
		slog.Debug("proxy: completion_tokens present but eval duration missing", "path", path, "model", model, "completion_tokens", parsed.CompletionTokens)
	}
	// KV cache pressure uses nanoseconds per token (native API only; zero for v1).
	if parsed.PromptEvalNs > 0 && parsed.PromptTokens > 0 {
		p.metrics.KVCachePressureRatio.WithLabelValues(modelLabels...).Set(
			float64(parsed.PromptEvalNs) / float64(parsed.PromptTokens),
		)
	}

	p.metrics.RequestsTotal.WithLabelValues(endpointLabels...).Inc()

	return nil
}

// parseNative parses timing fields from a native /api/generate or /api/chat response.
func (p *Proxy) parseNative(body []byte) (model string, info ModelInfo, parsed inferenceRequest, err error) {
	var gen ollama.GenerateResponse
	if err = json.Unmarshal(body, &gen); err != nil {
		return //nolint:nilerr // non-generate/streaming responses must not fail the proxy
	}
	if !gen.Done {
		return "", ModelInfo{}, inferenceRequest{}, nil
	}

	model = gen.Model
	info = p.mc.Get(context.Background(), model)

	const nsToSec = 1e9
	parsed.DurationSeconds = float64(gen.TotalDuration) / nsToSec
	if gen.LoadDuration > 0 {
		parsed.LoadDuration = float64(gen.LoadDuration) / nsToSec
	}
	if gen.PromptEvalDuration > 0 {
		parsed.PromptDuration = float64(gen.PromptEvalDuration) / nsToSec
		parsed.PromptEvalNs = gen.PromptEvalDuration
		parsed.PromptTokens = gen.PromptEvalCount
	}
	if gen.EvalDuration > 0 {
		parsed.EvalDuration = float64(gen.EvalDuration) / nsToSec
		parsed.CompletionTokens = gen.EvalCount
	}

	return model, info, parsed, nil
}

// parseOpenAI parses timing fields from an OpenAI-compatible /v1/* response.
// Timing fields are in milliseconds; seconds-derived fields remain zero when the
// upstream omits them so callers can distinguish "not sent" from "sent as 0".
func (p *Proxy) parseOpenAI(body []byte, resp *http.Response) (model string, info ModelInfo, parsed inferenceRequest) {
	var openaiResp ollama.OpenAIChatCompletionResponse
	if err := json.Unmarshal(body, &openaiResp); err != nil {
		return "", ModelInfo{}, inferenceRequest{} //nolint:nilerr // non-usage v1 responses (SSE chunks, errors) must not break the proxy
	}

	usage := openaiResp.Usage
	parsed.PromptTokens = usage.PromptTokens
	if parsed.PromptTokens == 0 && usage.InputTokens > 0 {
		parsed.PromptTokens = usage.InputTokens
	}
	parsed.CompletionTokens = usage.CompletionTokens
	if parsed.CompletionTokens == 0 && usage.OutputTokens > 0 {
		parsed.CompletionTokens = usage.OutputTokens
	}

	// Compute proxy-elapsed from X-Exporter-Timer header echoed by Ollama.
	// Used as fallback timing when upstream omits per-field timing (common for
	// streaming mode or minimal /v1/chat/completions responses, and the Messages API).
	if resp != nil {
		parsed.OpenAITiming.ProxyElapsedMs = proxyElapsedMs(resp)
	}

	// Store raw millisecond values for diagnostics.
	msToSec := 1e3 // convert milliseconds to seconds
	if usage.TotalTime > 0 {
		parsed.DurationSeconds = float64(usage.TotalTime) / msToSec
		parsed.OpenAITiming.TotalTime = usage.TotalTime
	}
	if usage.PromptTime > 0 {
		parsed.PromptDuration = float64(usage.PromptTime) / msToSec
		parsed.OpenAITiming.PromptTime = usage.PromptTime
	}
	if usage.CompletionTime > 0 {
		parsed.EvalDuration = float64(usage.CompletionTime) / msToSec
		parsed.OpenAITiming.CompletionTime = usage.CompletionTime
	}

	// Derive proxy-elapsed as total_time fallback when upstream omits it.
	if parsed.OpenAITiming.TotalTime == 0 && parsed.OpenAITiming.ProxyElapsedMs > 0 {
		parsed.OpenAITiming.TotalTime = parsed.OpenAITiming.ProxyElapsedMs
		parsed.DurationSeconds = float64(parsed.OpenAITiming.TotalTime) / msToSec
	}

	// Derive prompt/completion timing from proxy-elapsed when upstream omits them.
	// Split proxy-elapsed proportionally: prompt gets elapsed * prompt_tokens/(prompt+completion),
	// completion gets the remainder. This is a heuristic; per-field timings are rough.
	if parsed.PromptDuration == 0 && parsed.EvalDuration == 0 && parsed.OpenAITiming.ProxyElapsedMs > 0 {
		totalTokens := parsed.PromptTokens + parsed.CompletionTokens
		if totalTokens > 0 {
			promptRatio := float64(parsed.PromptTokens) / float64(totalTokens)
			parsed.OpenAITiming.PromptTime = int64(float64(parsed.OpenAITiming.ProxyElapsedMs) * promptRatio)
			parsed.PromptDuration = float64(parsed.OpenAITiming.PromptTime) / msToSec
			parsed.OpenAITiming.CompletionTime = parsed.OpenAITiming.ProxyElapsedMs - parsed.OpenAITiming.PromptTime
			parsed.EvalDuration = float64(parsed.OpenAITiming.CompletionTime) / msToSec
		} else if parsed.PromptTokens > 0 {
			// Only prompt tokens — treat entire elapsed as prompt.
			parsed.OpenAITiming.PromptTime = parsed.OpenAITiming.ProxyElapsedMs
			parsed.PromptDuration = float64(parsed.OpenAITiming.PromptTime) / msToSec
		} else if parsed.CompletionTokens > 0 {
			// Only completion tokens — treat entire elapsed as completion.
			parsed.OpenAITiming.CompletionTime = parsed.OpenAITiming.ProxyElapsedMs
			parsed.EvalDuration = float64(parsed.OpenAITiming.CompletionTime) / msToSec
		}
	} else if parsed.PromptDuration == 0 && parsed.OpenAITiming.ProxyElapsedMs > 0 {
		// Partial: only prompt missing.
		parsed.OpenAITiming.PromptTime = parsed.OpenAITiming.ProxyElapsedMs - parsed.OpenAITiming.CompletionTime
		if parsed.OpenAITiming.PromptTime > 0 {
			parsed.PromptDuration = float64(parsed.OpenAITiming.PromptTime) / msToSec
		}
	} else if parsed.EvalDuration == 0 && parsed.OpenAITiming.ProxyElapsedMs > 0 {
		// Partial: only completion missing.
		parsed.OpenAITiming.CompletionTime = parsed.OpenAITiming.ProxyElapsedMs - parsed.OpenAITiming.PromptTime
		if parsed.OpenAITiming.CompletionTime > 0 {
			parsed.EvalDuration = float64(parsed.OpenAITiming.CompletionTime) / msToSec
		}
	}

	// Model name must come from the request body — not all v1 responses include it.
	var reqModel string
	if len(body) > 0 {
		var req struct {
			Model string `json:"model"`
		}
		if json.Unmarshal(body, &req) == nil && req.Model != "" {
			reqModel = req.Model
		}
	}
	if reqModel == "" {
		reqModel = "_" // Prometheus convention for missing label values
	}

	info = p.mc.Get(context.Background(), reqModel)
	return reqModel, info, parsed
}
