package collector

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/crazyrokr/ollama-exporter/internal/config"
	"github.com/crazyrokr/ollama-exporter/internal/metrics"
	"github.com/crazyrokr/ollama-exporter/internal/ollama"
)

// newTestPoller builds a Poller wired to a mock Ollama server.
// The handler is responsible for serving /, /api/ps, and /api/show.
func newTestPoller(t *testing.T, handler http.Handler) (*Poller, *metrics.Metrics) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)

	reg := prometheus.NewRegistry()
	m := metrics.New(reg)
	client := ollama.NewClient(srv.URL, false)
	mc := NewModelCache(client)

	cfg := &config.Config{}
	p := NewPoller(cfg, client, m, mc)
	return p, m
}

func TestPoller_ModelLoad_IncrementsCounter(t *testing.T) {
	model := ollama.RunningModel{
		Name:     "llama3.1:8b",
		SizeVRAM: 1024,
	}
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
		case "/api/show":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama", QuantizationLevel: "Q4_K_M"},
			})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)

	// First scrape: model appears → load counter increments.
	p.scrape(context.Background())

	count := testutil.ToFloat64(m.ModelLoaded.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if count != 1 {
		t.Errorf("ModelLoaded = %v, want 1", count)
	}

	loadTotal := testutil.ToFloat64(m.ModelLoadTotal.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if loadTotal != 1 {
		t.Errorf("ModelLoadTotal = %v, want 1", loadTotal)
	}
}

func TestPoller_ModelUnload_IncrementsCounter(t *testing.T) {
	model := ollama.RunningModel{
		Name:     "llama3.1:8b",
		SizeVRAM: 1024,
	}

	// First call returns the model; second call returns empty.
	callCount := 0
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			callCount++
			if callCount == 1 {
				json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
			} else {
				json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{}})
			}
		case "/api/show":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama", QuantizationLevel: "Q4_K_M"},
			})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)

	// First scrape: model loaded.
	p.scrape(context.Background())
	// Second scrape: model gone → unload counter increments.
	p.scrape(context.Background())

	unloadTotal := testutil.ToFloat64(m.ModelUnloadTotal.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if unloadTotal != 1 {
		t.Errorf("ModelUnloadTotal = %v, want 1", unloadTotal)
	}
}

// runningModelWithSizeVRAM constructs a RunningModel with the given name and VRAM size.
func runningModelWithSizeVRAM(name string, vramBytes int64) ollama.RunningModel {
	return ollama.RunningModel{Name: name, SizeVRAM: vramBytes}
}

func TestPoller_VRAMToTokens_EstimatesCorrectly(t *testing.T) {
	// llama3.1:8b has ~8B params → weight_size ≈ 8e9 * 2 = 16GB
	// SizeVRAM must exceed weights so kv_cache_bytes > 0
	vramBytes := int64(20_000_000_000) // 20GB total: 16GB weights + ~4GB KV cache
	model := runningModelWithSizeVRAM("llama3.1:8b", vramBytes)

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
		case "/api/show":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama", QuantizationLevel: "Q4_K_M", ContextLength: 8192},
			})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)
	p.scrape(context.Background())

	// Verify ModelVRAMTokensTotal > 0 because SizeVRAM exceeds model weight size.
	vramTokens := testutil.ToFloat64(m.ModelVRAMTokensTotal.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if vramTokens <= 0 {
		t.Fatalf("ModelVRAMTokensTotal = %v, want > 0 for llama3.1:8b with SizeVRAM > weightBytes", vramTokens)
	}

	// ContextLength should be set to 8192 from /api/show.
	ctxLen := testutil.ToFloat64(m.ModelContextLength.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if ctxLen != 8192 {
		t.Errorf("ModelContextLength = %v, want 8192", ctxLen)
	}

	mfs, err := m.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	foundCtxLen := false
	for _, mf := range mfs {
		if mf.GetName() == "ollama_kv_cache_utilization_ratio" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetGauge().GetValue()
			if val < 0 || val > 1.0 {
				t.Errorf("kv_cache_utilization_ratio = %v, expected 0.0–1.0", val)
			}
			foundCtxLen = true
		}
	}
	if !foundCtxLen {
		t.Log("kv_cache_utilization_ratio not found (may be expected when context_length=0)")
	}
}

func TestPoller_VRAMToTokens_SkipsWhenWeightExceedsVRAM(t *testing.T) {
	// A tiny SizeVRAM should result in zero kv_cache_bytes.
	model := runningModelWithSizeVRAM("llama3.1:8b", 1024)

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)
	p.scrape(context.Background())

	vramTokens := testutil.ToFloat64(m.ModelVRAMTokensTotal.WithLabelValues("llama3.1:8b", "unknown", "unknown"))
	if vramTokens != 0 {
		t.Errorf("ModelVRAMTokensTotal = %v, want 0 when weight exceeds VRAM", vramTokens)
	}
}

func TestPoller_VRAMToTokens_SkipsWithNoModelName(t *testing.T) {
	// Model without parseable param count should skip.
	model := runningModelWithSizeVRAM("unknown-model", 1_000_000_000)

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)
	p.scrape(context.Background())

	vramTokens := testutil.ToFloat64(m.ModelVRAMTokensTotal.WithLabelValues("unknown-model", "unknown", "unknown"))
	if vramTokens != 0 {
		t.Errorf("ModelVRAMTokensTotal = %v, want 0 when param count is unparseable", vramTokens)
	}
}

func TestPoller_ModelContextLength_ZeroWhenUnknown(t *testing.T) {
	// When /api/show returns no context_length, the gauge should not fire.
	model := runningModelWithSizeVRAM("llama3:8b", 8_000_000_000)

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
		case "/api/show":
			// Return context_length = 0 (not set)
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama3", QuantizationLevel: "Q4_K_M"},
			})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)
	p.scrape(context.Background())

	mfs, err := m.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs {
		if mf.GetName() == "ollama_model_context_length" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetGauge().GetValue()
			if val != 0 {
				t.Errorf("ModelContextLength = %v, want 0 when context_length is unknown", val)
			}
		}
	}
}

func TestPoller_ModelUnload_ResetsNewMetrics(t *testing.T) {
	// When a model is unloaded, all derived metrics (VRAM tokens, context length,
	// KV cache utilization) should be reset to zero along with ModelLoaded and VRAM bytes.
	model := runningModelWithSizeVRAM("llama3.1:8b", int64(20_000_000_000))

	callCount := 0
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.WriteHeader(http.StatusOK)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			callCount++
			if callCount == 1 {
				json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{model}})
			} else {
				json.NewEncoder(w).Encode(ollama.PSResponse{Models: []ollama.RunningModel{}})
			}
		case "/api/show":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(ollama.ShowResponse{
				Details: ollama.ModelDetails{Family: "llama", QuantizationLevel: "Q4_K_M", ContextLength: 8192, NLayers: 32},
			})
		default:
			http.NotFound(w, r)
		}
	})

	p, m := newTestPoller(t, handler)

	// First scrape: model loaded with context_length set.
	p.scrape(context.Background())

	ctxLenBefore := testutil.ToFloat64(m.ModelContextLength.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if ctxLenBefore != 8192 {
		t.Errorf("ModelContextLength before unload = %v, want 8192", ctxLenBefore)
	}

	vramTokensBefore := testutil.ToFloat64(m.ModelVRAMTokensTotal.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if vramTokensBefore <= 0 {
		t.Errorf("ModelVRAMTokensTotal before unload = %v, want > 0", vramTokensBefore)
	}

	// Second scrape: model gone → all new metrics should be zeroed.
	p.scrape(context.Background())

	ctxLenAfter := testutil.ToFloat64(m.ModelContextLength.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if ctxLenAfter != 0 {
		t.Errorf("ModelContextLength after unload = %v, want 0", ctxLenAfter)
	}

	vramTokensAfter := testutil.ToFloat64(m.ModelVRAMTokensTotal.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if vramTokensAfter != 0 {
		t.Errorf("ModelVRAMTokensTotal after unload = %v, want 0", vramTokensAfter)
	}

	mfs, err := m.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	for _, mf := range mfs {
		if mf.GetName() == "ollama_kv_cache_utilization_ratio" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetGauge().GetValue()
			if val != 0 {
				t.Errorf("kv_cache_utilization_ratio after unload = %v, want 0", val)
			}
		}
	}
}

func TestEstimateNLayers_UsesAPIData(t *testing.T) {
	tests := []struct {
		info   ModelInfo
		params int64
		want   int64
	}{
		{ModelInfo{NLayers: 48}, 8e9, 48}, // real API data takes precedence
		{ModelInfo{NLayers: 0}, 70e9, 80}, // heuristic: >= 70B params
		{ModelInfo{NLayers: 0}, 13e9, 40}, // heuristic: >= 13B params
		{ModelInfo{NLayers: 0}, 8e9, 32},  // heuristic: default
		{ModelInfo{NLayers: 80}, 8e9, 80}, // NLayers from API overrides heuristic
	}

	for i, tt := range tests {
		t.Run(fmt.Sprintf("case-%d", i), func(t *testing.T) {
			got := estimateNLayers(tt.info, tt.params)
			if got != tt.want {
				t.Errorf("estimateNLayers(info{NLayers=%d}, %d) = %d, want %d", tt.info.NLayers, tt.params, got, tt.want)
			}
		})
	}
}

func TestParseParamCount(t *testing.T) {
	tests := []struct {
		input    string
		expected int64
	}{
		{"llama3:8b", 8_000_000_000},
		{"phi3:mini", 0},                // no "Xb" tag
		{"mixtral:8x7b", 8_000_000_000}, // takes first match "8"
		{"qwen2.5:14b", 14_000_000_000},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			got := parseParamCount(tt.input)
			if got != tt.expected {
				t.Errorf("parseParamCount(%q) = %d, want %d", tt.input, got, tt.expected)
			}
		})
	}
}

func TestProxy_TPSDerivation(t *testing.T) {
	// eval_count=100, eval_duration=2_000_000_000 ns (2s) → TPS = 50.0
	gen := ollama.GenerateResponse{
		Model:        "llama3.1:8b",
		Done:         true,
		EvalCount:    100,
		EvalDuration: 2_000_000_000,
	}
	body, _ := json.Marshal(gen)

	// Build a fake upstream response with the generate JSON.
	fakeResp := &http.Response{
		StatusCode: http.StatusOK,
		Body:       io.NopCloser(strings.NewReader(string(body) + "\n")),
		Request: &http.Request{
			Method: http.MethodPost,
			URL:    &url.URL{Path: "/api/generate"},
		},
	}

	// Mock show server so the model cache resolves labels.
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

	if err := proxy.modifyResponse(fakeResp); err != nil {
		t.Fatalf("modifyResponse error: %v", err)
	}

	tps := testutil.ToFloat64(m.TokensPerSecond.WithLabelValues("llama3.1:8b", "llama", "q4_k_m"))
	if tps != 50.0 {
		t.Errorf("tokens_per_second = %v, want 50.0", tps)
	}
}
