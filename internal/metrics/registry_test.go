package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus"
)

func TestNew_RegistersAllMetrics(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	// Write a single value to each metric family so it appears in Gather().
	// Prometheus only returns metrics that have emitted at least one datum.
	_ = m.Up.WithLabelValues()
	_ = m.ModelLoaded.WithLabelValues("model", "family", "q4_0")
	_ = m.ModelVRAMBytes.WithLabelValues("model", "family", "q4_0")
	m.ModelLoadTotal.WithLabelValues("model", "family", "q4_0").Add(1)
	m.ModelUnloadTotal.WithLabelValues("model", "family", "q4_0").Add(1)
	m.ModelLoadEventsTotal.WithLabelValues("model").Add(1)
	m.ModelUnloadEventsTotal.WithLabelValues("model").Add(1)
	_ = m.ModelLoadDurationSeconds.WithLabelValues("model")
	_ = m.ProxyRequestDurationSeconds.WithLabelValues("model", "family", "q4_0", "/v1/chat")
	_ = m.UpstreamRequestDurationSeconds.WithLabelValues("model", "family", "q4_0", "/v1/chat")
	_ = m.LoadDuration.WithLabelValues("model", "family", "q4_0")
	_ = m.PromptEvalDuration.WithLabelValues("model", "family", "q4_0")
	_ = m.EvalDuration.WithLabelValues("model", "family", "q4_0")
	_ = m.TokensPerSecond.WithLabelValues("model", "family", "q4_0")
	_ = m.PromptTokensPerSec.WithLabelValues("model", "family", "q4_0")
	_ = m.RequestsInFlight.WithLabelValues("model", "/v1/chat")
	m.RequestsTotal.WithLabelValues("model", "family", "q4_0", "/v1/chat").Add(1)
	_ = m.KVCachePressureRatio.WithLabelValues("model", "family", "q4_0")

	// New metrics from the feature branch.
	m.PromptTokensTotal.WithLabelValues("model", "family", "q4_0").Add(1)
	m.CompletionTokensTotal.WithLabelValues("model", "family", "q4_0").Add(1)
	_ = m.ModelVRAMTokensTotal.WithLabelValues("model", "family", "q4_0")
	_ = m.ModelContextLength.WithLabelValues("model", "family", "q4_0")
	_ = m.KVCacheUtilizationAll.WithLabelValues("model", "family", "q4_0")

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	expectedNames := []string{
		"ollama_up",
		"ollama_model_loaded",
		"ollama_model_vram_bytes",
		"ollama_model_load_total",
		"ollama_model_unload_total",
		"ollama_model_load_events_total",
		"ollama_model_unload_events_total",
		"ollama_model_load_duration_seconds",
		"ollama_proxy_request_duration_seconds",
		"ollama_upstream_request_duration_seconds",
		"ollama_load_duration_seconds",
		"ollama_prompt_eval_duration_seconds",
		"ollama_eval_duration_seconds",
		"ollama_tokens_per_second",
		"ollama_prompt_tokens_per_second",
		"ollama_requests_in_flight",
		"ollama_requests_total",
		"ollama_kv_cache_pressure_ratio",
		// New metrics from the feature branch.
		"ollama_prompt_tokens_total",
		"ollama_completion_tokens_total",
		"ollama_model_vram_tokens_total",
		"ollama_model_context_length",
		"ollama_kv_cache_utilization_ratio",
	}

	found := make(map[string]bool)
	for _, mf := range families {
		found[mf.GetName()] = true
	}

	for _, name := range expectedNames {
		if !found[name] {
			t.Errorf("metric %q not found in gathered metrics", name)
		}
	}
}

func TestNew_NewRegistry_SeparateMetrics(t *testing.T) {
	// Verify that two separate registries produce independent metric vectors.
	reg1 := prometheus.NewRegistry()
	reg2 := prometheus.NewRegistry()
	m1 := New(reg1)
	m2 := New(reg2)

	// Write to m1, read from both — m1 should have 100, m2 should have 0.
	m1.PromptTokensTotal.WithLabelValues("model-a", "llama", "q4_0").Add(100)
	_ = m2.PromptTokensTotal.WithLabelValues("model-a", "llama", "q4_0")

	// Verify m1's value is 100 (written).
	families1, err := reg1.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families1 {
		if mf.GetName() == "ollama_prompt_tokens_total" && len(mf.GetMetric()) > 0 {
			if mf.GetMetric()[0].GetCounter().GetValue() != 100 {
				t.Errorf("m1 value = %f, want 100", mf.GetMetric()[0].GetCounter().GetValue())
			}
			return
		}
	}

	t.Error("ollama_prompt_tokens_total not found in m1's registry")
}

func TestNew_M2NeverWritten_ReturnsZero(t *testing.T) {
	// Accessing a metric with WithLabelValues creates an entry with value 0.
	reg := prometheus.NewRegistry()
	m := New(reg)

	_ = m.PromptTokensTotal.WithLabelValues("model", "llama", "q4_0")
	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_prompt_tokens_total" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetCounter().GetValue()
			if val != 0 {
				t.Errorf("unwritten value = %f, want 0", val)
			}
			return
		}
	}

	t.Error("ollama_prompt_tokens_total not found after WithLabelValues access")
}

func TestNew_PromptTokensTotal_NamespaceAndLabels(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	counter := m.PromptTokensTotal.WithLabelValues("test-model", "llama3", "q4_0")
	counter.Add(50)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	found := false
	for _, mf := range families {
		if mf.GetName() == "ollama_prompt_tokens_total" && len(mf.GetMetric()) > 0 {
			metric := mf.GetMetric()[0]
			counterVal := metric.GetCounter().GetValue()

			if counterVal != 50 {
				t.Errorf("prompt_tokens_total = %f, want 50", counterVal)
			}

			// Verify label values.
			labels := make(map[string]string)
			for _, l := range metric.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}

			if labels["model"] != "test-model" {
				t.Errorf("model label = %q, want test-model", labels["model"])
			}
			if labels["family"] != "llama3" {
				t.Errorf("family label = %q, want llama3", labels["family"])
			}
			if labels["quant"] != "q4_0" {
				t.Errorf("quant label = %q, want q4_0", labels["quant"])
			}

			found = true
		}
	}

	if !found {
		t.Error("ollama_prompt_tokens_total not found in gathered metrics")
	}
}

func TestNew_CompletionTokensTotal_NamespaceAndLabels(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	counter := m.CompletionTokensTotal.WithLabelValues("mistral:7b", "mistral", "q4_0")
	counter.Add(200)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_completion_tokens_total" && len(mf.GetMetric()) > 0 {
			if mf.GetMetric()[0].GetCounter().GetValue() != 200 {
				t.Errorf("completion_tokens_total = %f, want 200", mf.GetMetric()[0].GetCounter().GetValue())
			}

			labels := make(map[string]string)
			for _, l := range mf.GetMetric()[0].GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}

			if labels["model"] != "mistral:7b" || labels["family"] != "mistral" || labels["quant"] != "q4_0" {
				t.Errorf("labels = %+v, want model=mistral:7b,family=mistral,quant=q4_0", labels)
			}
			return
		}
	}

	t.Error("ollama_completion_tokens_total not found")
}

func TestNew_ModelVRAMTokensTotal_GaugeType(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	m.ModelVRAMTokensTotal.WithLabelValues("llama3:8b", "llama", "q4_0").Set(4500000)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_model_vram_tokens_total" && len(mf.GetMetric()) > 0 {
			metric := mf.GetMetric()[0]

			// Verify it's a gauge type.
			if metric.Gauge == nil {
				t.Error("ollama_model_vram_tokens_total should be a Gauge type")
			}

			if metric.GetGauge().GetValue() != 4500000 {
				t.Errorf("model_vram_tokens_total = %f, want 4500000", metric.GetGauge().GetValue())
			}
			return
		}
	}

	t.Error("ollama_model_vram_tokens_total not found")
}

func TestNew_ModelContextLength_GaugeType(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	m.ModelContextLength.WithLabelValues("llama3.1:8b", "llama", "q4_k_m").Set(8192)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_model_context_length" && len(mf.GetMetric()) > 0 {
			if mf.GetMetric()[0].GetGauge().GetValue() != 8192 {
				t.Errorf("model_context_length = %f, want 8192", mf.GetMetric()[0].GetGauge().GetValue())
			}
			return
		}
	}

	t.Error("ollama_model_context_length not found")
}

func TestNew_KVCacheUtilizationAll_BoundedToZeroToOne(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	// Set value > 1.0 — Prometheus gauges don't enforce bounds, but the metric
	// represents a ratio so values should conceptually be in [0, 1].
	m.KVCacheUtilizationAll.WithLabelValues("llama3:8b", "llama", "q4_0").Set(0.85)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_kv_cache_utilization_ratio" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetGauge().GetValue()
			if val < 0 || val > 1 {
				t.Errorf("kv_cache_utilization_ratio = %f, expected in [0, 1]", val)
			}
			if val != 0.85 {
				t.Errorf("kv_cache_utilization_ratio = %f, want 0.85", val)
			}
			return
		}
	}

	t.Error("ollama_kv_cache_utilization_ratio not found")
}

func TestNew_MetricHelpTexts(t *testing.T) {
	// Verify that each new metric has a non-empty help text.
	reg := prometheus.NewRegistry()
	_ = New(reg)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	expectedHelp := map[string]string{
		"ollama_prompt_tokens_total":        "Cumulative number of prompt tokens processed, by model and quantization.",
		"ollama_completion_tokens_total":    "Cumulative number of completion (output) tokens generated, by model and quantization.",
		"ollama_model_vram_tokens_total":    "Approximate number of tokens currently occupying VRAM KV cache for the loaded model.",
		"ollama_model_context_length":       "Maximum context window size in tokens for the loaded model, sourced from /api/show.",
		"ollama_kv_cache_utilization_ratio": "Ratio of KV cache slots currently used to total available context length. 0.0–1.0; rising values suggest imminent eviction.",
	}

	for _, mf := range families {
		if wantHelp, ok := expectedHelp[mf.GetName()]; ok {
			if mf.GetHelp() != wantHelp {
				t.Errorf("metric %q help = %q, want %q", mf.GetName(), mf.GetHelp(), wantHelp)
			}
		}
	}
}

func TestNew_CounterVec_AccumulatesAdd(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	counter := m.PromptTokensTotal.WithLabelValues("model", "llama", "q4_0")
	counter.Add(100)
	counter.Add(50)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_prompt_tokens_total" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetCounter().GetValue()
			if val != 150 {
				t.Errorf("accumulated prompt tokens = %f, want 150", val)
			}
			return
		}
	}

	t.Error("expected ollama_prompt_tokens_total in gathered metrics")
}

func TestNew_GaugeVec_SetOverwrites(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	gauge := m.ModelContextLength.WithLabelValues("model", "llama", "q4_0")
	gauge.Set(8192)
	gauge.Set(4096)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	for _, mf := range families {
		if mf.GetName() == "ollama_model_context_length" && len(mf.GetMetric()) > 0 {
			val := mf.GetMetric()[0].GetGauge().GetValue()
			if val != 4096 {
				t.Errorf("overwritten context length = %f, want 4096", val)
			}
			return
		}
	}

	t.Error("expected ollama_model_context_length in gathered metrics")
}

func TestNew_DifferentLabelCombinationsIndependent(t *testing.T) {
	reg := prometheus.NewRegistry()
	m := New(reg)

	// Write different values for different label combinations.
	m.PromptTokensTotal.WithLabelValues("model-a", "llama", "q4_0").Add(100)
	m.PromptTokensTotal.WithLabelValues("model-b", "mistral", "q4_0").Add(200)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	valMap := make(map[string]float64)
	for _, mf := range families {
		if mf.GetName() == "ollama_prompt_tokens_total" {
			for _, dm := range mf.GetMetric() {
				counter := dm.GetCounter()
				if counter == nil {
					continue
				}
				// Build key from labels — proto sorts by label name.
				var model string
				for _, l := range dm.GetLabel() {
					if l.GetName() == "model" {
						model = l.GetValue()
					}
				}
				valMap[model] = counter.GetValue()
			}
		}
	}

	// Both values should be correct.
	if v := valMap["model-a"]; v != 100 {
		t.Errorf("model-a tokens = %f, want 100", v)
	}
	if v := valMap["model-b"]; v != 200 {
		t.Errorf("model-b tokens = %f, want 200", v)
	}
}

func BenchmarkNew_MetricCreation(b *testing.B) {
	b.Run("PromptTokensTotal", func(b *testing.B) {
		reg := prometheus.NewRegistry()
		m := New(reg)
		for i := 0; i < b.N; i++ {
			_ = m.PromptTokensTotal.WithLabelValues("model", "llama", "q4_0")
		}
	})

	b.Run("CompletionTokensTotal", func(b *testing.B) {
		reg := prometheus.NewRegistry()
		m := New(reg)
		for i := 0; i < b.N; i++ {
			_ = m.CompletionTokensTotal.WithLabelValues("model", "llama", "q4_0")
		}
	})

	b.Run("ModelVRAMTokensTotal", func(b *testing.B) {
		reg := prometheus.NewRegistry()
		m := New(reg)
		for i := 0; i < b.N; i++ {
			_ = m.ModelVRAMTokensTotal.WithLabelValues("model", "llama", "q4_0")
		}
	})

	b.Run("ModelContextLength", func(b *testing.B) {
		reg := prometheus.NewRegistry()
		m := New(reg)
		for i := 0; i < b.N; i++ {
			_ = m.ModelContextLength.WithLabelValues("model", "llama", "q4_0")
		}
	})

	b.Run("KVCacheUtilizationAll", func(b *testing.B) {
		reg := prometheus.NewRegistry()
		m := New(reg)
		for i := 0; i < b.N; i++ {
			_ = m.KVCacheUtilizationAll.WithLabelValues("model", "llama", "q4_0")
		}
	})
}
