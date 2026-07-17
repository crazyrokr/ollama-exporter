package collector

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"strings"
	"sync"
	"time"

	"github.com/crazyrokr/ollama-exporter/internal/config"
	"github.com/crazyrokr/ollama-exporter/internal/metrics"
	"github.com/crazyrokr/ollama-exporter/internal/ollama"
)

// Poller scrapes /api/ps and /api/tags on a fixed interval,
// tracking model lifecycle events and VRAM state.
type Poller struct {
	cfg     *config.Config
	client  *ollama.Client
	metrics *metrics.Metrics
	mc      *ModelCache

	mu          sync.RWMutex    // protects prevLoaded and initialized
	prevLoaded  map[string]bool // tracks which models were loaded last tick
	initialized bool            // true after the first successful scrape
}

// NewPoller constructs a Poller.
func NewPoller(cfg *config.Config, client *ollama.Client, m *metrics.Metrics, mc *ModelCache) *Poller {
	return &Poller{
		cfg:        cfg,
		client:     client,
		metrics:    m,
		mc:         mc,
		prevLoaded: make(map[string]bool),
	}
}

// Start runs the polling loop until ctx is cancelled.
func (p *Poller) Start(ctx context.Context) {
	ticker := time.NewTicker(p.cfg.PollInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.scrape(ctx)
		}
	}
}

func (p *Poller) scrape(ctx context.Context) {
	// Health check.
	if err := p.client.Health(ctx); err != nil {
		p.metrics.Up.WithLabelValues().Set(0)
		slog.Warn("ollama health check failed", "err", err)
		return
	}
	p.metrics.Up.WithLabelValues().Set(1)

	// Scrape running models.
	ps, err := p.client.PS(ctx)
	if err != nil {
		slog.Warn("failed to scrape /api/ps", "err", err)
		return
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	currentLoaded := make(map[string]bool)
	for _, m := range ps.Models {
		info := p.mc.Get(ctx, m.Name)
		labels := []string{m.Name, info.Family, info.Quant}

		p.metrics.ModelLoaded.WithLabelValues(labels...).Set(1)
		p.metrics.ModelVRAMBytes.WithLabelValues(labels...).Set(float64(m.SizeVRAM))

		if m.SizeVRAM > 0 {
			paramCount := parseParamCount(m.Name)
			if paramCount > 0 {
				weightBytes := paramCount * int64(2) // FP16 weights
				if kvCacheBytes := m.SizeVRAM - weightBytes; kvCacheBytes > 0 {
					var contextLength float64
					if info.ContextLength > 0 {
						contextLength = float64(info.ContextLength)
					} else {
						contextLength = estimateContextFromParams(paramCount)
					}
					perTokenCost := estimatePerTokenCost(m.Name, info)
					if perTokenCost <= 0 {
						perTokenCost = 512.0 // default fallback
					}
					vramTokens := kvCacheBytes / int64(perTokenCost)
					p.metrics.ModelVRAMTokensTotal.WithLabelValues(labels...).Set(float64(vramTokens))
					if contextLength > 0 {
						p.metrics.ModelContextLength.WithLabelValues(labels...).Set(contextLength)
						utilRatio := float64(vramTokens) / contextLength
						if utilRatio > 1.0 {
							utilRatio = 1.0
						}
						p.metrics.KVCacheUtilizationAll.WithLabelValues(labels...).Set(utilRatio)
					}
				}
			}
		}

		currentLoaded[m.Name] = true

		if !p.prevLoaded[m.Name] {
			// Model newly appeared — increment the cumulative load counter.
			p.metrics.ModelLoadTotal.WithLabelValues(labels...).Inc()

			// Only fire the lifecycle events counter after the first scrape.
			// On startup we don't know when the model was loaded, so we treat
			// whatever is present as already loaded and skip the event.
			if p.initialized {
				p.metrics.ModelLoadEventsTotal.WithLabelValues(m.Name).Inc()
			}
		}
	}

	// Detect unloads: models present last tick but absent now.
	for name := range p.prevLoaded {
		if !currentLoaded[name] {
			info := p.mc.Get(ctx, name)
			p.metrics.ModelLoaded.WithLabelValues(name, info.Family, info.Quant).Set(0)
			p.metrics.ModelVRAMBytes.WithLabelValues(name, info.Family, info.Quant).Set(0)
			p.metrics.ModelVRAMTokensTotal.WithLabelValues(name, info.Family, info.Quant).Set(0)
			p.metrics.ModelContextLength.WithLabelValues(name, info.Family, info.Quant).Set(0)
			p.metrics.KVCacheUtilizationAll.WithLabelValues(name, info.Family, info.Quant).Set(0)
			p.metrics.ModelUnloadTotal.WithLabelValues(name, info.Family, info.Quant).Inc()
			p.metrics.ModelUnloadEventsTotal.WithLabelValues(name).Inc()
		}
	}

	p.prevLoaded = currentLoaded
	p.initialized = true
}

// parseParamCount extracts the parameter count from an Ollama model tag.
// e.g. "llama3:8b" → 8e9, "phi3:mini" → 0 (unparseable), "mixtral:8x7b" → 8e9.
func parseParamCount(tag string) int64 {
	_, afterColon, found := strings.Cut(tag, ":")
	if !found || afterColon == "" {
		return 0
	}
	// Extract the leading numeric part (handles "8b", "8x7b", etc.).
	var count float64
	n, err := fmt.Sscanf(afterColon, "%f", &count)
	if n != 1 || err != nil || count <= 0 {
		return 0
	}
	return int64(count * 1e9)
}

// estimateContextFromParams returns a rough context length estimate based on
// the model's parameter count. Used as a fallback when /api/show is unavailable.
func estimateContextFromParams(params int64) float64 {
	if params >= 70e9 {
		return 131_072 // ~128k for very large models
	} else if params >= 40e9 {
		return 65_536
	} else if params >= 13e9 {
		return 131_072 // llama-3.1-13b uses 128k
	}
	return 8_192 // default for small models (7B and below)
}

// estimatePerTokenCost estimates the bytes per token for KV cache memory based on
// the model's architecture parameters. Returns 0 when inputs are unavailable so
// callers can use their own default.
func estimatePerTokenCost(modelName string, info ModelInfo) float64 {
	if info.ContextLength <= 0 {
		return 0
	}
	paramCount := parseParamCount(modelName)
	if paramCount <= 0 {
		return 0
	}

	nLayers := estimateNLayers(info, paramCount)
	numQueryHeads := estimateNumQueryHeads(paramCount)

	// head_dim ≈ sqrt(params / (2 * n_layers)) / num_query_heads
	headDim := math.Sqrt(float64(paramCount)/(2*float64(nLayers))) / float64(numQueryHeads)
	return float64(nLayers) * 2.0 * headDim
}

// estimateNLayers returns the actual layer count from API data, falling back to
// param-count-based heuristics for common model families.
func estimateNLayers(info ModelInfo, params int64) int64 {
	if info.NLayers > 0 {
		return info.NLayers
	}
	switch {
	case params >= 70e9:
		return 80 // llama-3-70b
	case params >= 13e9:
		return 40
	default:
		return 32 // llama-3-8b, mistral-7b, etc.
	}
}

// estimateNumQueryHeads returns an approximation of the attention head count
// based on parameter size alone. Architecture-specific heuristics.
func estimateNumQueryHeads(params int64) int64 {
	switch {
	case params >= 70e9:
		return 64
	case params >= 40e9:
		return 8
	default:
		return 32 // llama-3-8b has 32; mistral-7b has 8 (heuristic underestimates)
	}
}
