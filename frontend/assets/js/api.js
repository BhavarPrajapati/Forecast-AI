/**
 * ForecastAI API Client
 * =======================
 * WHY: Centralized API layer keeps all HTTP calls in one place.
 *      Easy to swap backend URL, add auth headers, handle errors globally.
 * HOW: Wrapper around fetch() with JWT injection, error handling, retry logic.
 * REAL-WORLD: Every production SaaS has a typed API client (Axios, fetch wrappers).
 */

const API_BASE = window.API_BASE || "http://localhost:8000";

// ── Token Management ──────────────────────────────────────────────────────────

const Auth = {
  token: null,
  user: null,

  getToken() {
    return this.token || localStorage.getItem("forecastai_token");
  },

  setSession(token, user) {
    this.token = token;
    this.user = user;
    localStorage.setItem("forecastai_token", token);
    localStorage.setItem("forecastai_user", JSON.stringify(user));
  },

  clearSession() {
    this.token = null;
    this.user = null;
    localStorage.removeItem("forecastai_token");
    localStorage.removeItem("forecastai_user");
  },

  isAuthenticated() {
    return !!this.getToken();
  },

  restoreSession() {
    const token = localStorage.getItem("forecastai_token");
    const user = localStorage.getItem("forecastai_user");
    if (token && user) {
      this.token = token;
      this.user = JSON.parse(user);
      return true;
    }
    return false;
  }
};


// ── Base Fetcher ───────────────────────────────────────────────────────────────

async function apiFetch(endpoint, options = {}) {
  const token = Auth.getToken();

  // Start with auth header
  const headers = {};
  if (token) headers["Authorization"] = `Bearer ${token}`;

  // Only set Content-Type for non-FormData requests
  if (!(options.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
  }

  // Merge any extra headers (but never override Authorization)
  if (options.headers) {
    Object.entries(options.headers).forEach(([k, v]) => {
      if (k.toLowerCase() !== "authorization") headers[k] = v;
    });
  }

  const response = await fetch(`${API_BASE}${endpoint}`, {
    ...options,
    headers,
  });

  // Handle 401 → logout
  if (response.status === 401) {
    Auth.clearSession();
    window.location.reload();
    return;
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const error = data.detail || data.message || `HTTP ${response.status}`;
    throw new Error(error);
  }

  return data;
}


// ── Authentication APIs ────────────────────────────────────────────────────────

const AuthAPI = {
  async login(email, password) {
    const data = await apiFetch("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
    Auth.setSession(data.token, data.user);
    return data;
  },

  async register(userData) {
    const data = await apiFetch("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(userData),
    });
    Auth.setSession(data.token, data.user);
    return data;
  },

  async getMe() {
    return apiFetch("/api/auth/me");
  },
};


// ── Dataset APIs ───────────────────────────────────────────────────────────────

const DatasetAPI = {
  async upload(file, description = "") {
    const formData = new FormData();
    formData.append("file", file);
    if (description) formData.append("description", description);

    return apiFetch("/api/datasets/upload", {
      method: "POST",
      body: formData,
      // Do NOT pass headers here — apiFetch handles Auth + removes Content-Type for FormData
    });
  },

  async list() {
    return apiFetch("/api/datasets");
  },

  async preview(datasetId, rows = 20) {
    return apiFetch(`/api/datasets/${datasetId}/preview?rows=${rows}`);
  },

  async getSampleUrl() {
    return `${API_BASE}/api/datasets/sample`;
  },
};


// ── Model Training APIs ────────────────────────────────────────────────────────

const ModelAPI = {
  async startTraining(datasetId, product, models = null) {
    return apiFetch("/api/models/train", {
      method: "POST",
      body: JSON.stringify({
        dataset_id: datasetId,
        product,
        models: models || ["ARIMA", "SARIMA", "Prophet", "LSTM"],
      }),
    });
  },

  async getStatus(jobId) {
    return apiFetch(`/api/models/status/${jobId}`);
  },

  async listJobs() {
    return apiFetch("/api/models/jobs");
  },

  /**
   * Poll job status until complete.
   * WHY: Training is async — we poll every 3s instead of holding connection open.
   * HOW: Exponential backoff would be better in production.
   */
  async waitForCompletion(jobId, onUpdate, maxWaitMs = 600000) {
    const start = Date.now();
    let pollInterval = 3000;

    return new Promise((resolve, reject) => {
      const poll = async () => {
        if (Date.now() - start > maxWaitMs) {
          reject(new Error("Training timeout exceeded"));
          return;
        }

        try {
          const status = await ModelAPI.getStatus(jobId);
          onUpdate(status);

          if (status.status === "completed") {
            resolve(status);
          } else if (status.status === "failed") {
            reject(new Error(status.error || "Training failed"));
          } else {
            setTimeout(poll, pollInterval);
          }
        } catch (e) {
          setTimeout(poll, pollInterval * 2);  // Back off on error
        }
      };

      poll();
    });
  },
};


// ── Forecast APIs ──────────────────────────────────────────────────────────────

const ForecastAPI = {
  async generate(jobId, product, steps = 30, modelName = null) {
    return apiFetch("/api/forecast", {
      method: "POST",
      body: JSON.stringify({
        job_id: jobId,
        product,
        steps,
        model_name: modelName || undefined,
      }),
    });
  },
};


// ── Analytics APIs ─────────────────────────────────────────────────────────────

const AnalyticsAPI = {
  async getDashboard(datasetId) {
    return apiFetch(`/api/analytics/dashboard?dataset_id=${datasetId}`);
  },

  async getSeasonality(datasetId, product = null) {
    const params = new URLSearchParams({ dataset_id: datasetId });
    if (product) params.append("product", product);
    return apiFetch(`/api/analytics/seasonality/${datasetId}?${params}`);
  },
};


// ── System APIs ────────────────────────────────────────────────────────────────

const SystemAPI = {
  async healthCheck() {
    try {
      const data = await apiFetch("/api/health");
      return { ok: true, ...data };
    } catch {
      return { ok: false };
    }
  },
};


// ── Mock Data (for demo when backend is offline) ──────────────────────────────

const MockData = {
  getDashboard() {
    const days = 90;
    const base = 500;
    const dates = Array.from({ length: days }, (_, i) => {
      const d = new Date();
      d.setDate(d.getDate() - (days - i));
      return d.toISOString().split("T")[0];
    });
    const demand = dates.map((d, i) => {
      const trend = base + i * 2;
      const seasonal = 80 * Math.sin((2 * Math.PI * i) / 7);
      const noise = (Math.random() - 0.5) * 60;
      return Math.max(0, Math.round(trend + seasonal + noise));
    });

    return {
      kpis: {
        total_demand: demand.reduce((a, b) => a + b, 0),
        avg_daily_demand: Math.round(demand.reduce((a, b) => a + b, 0) / days),
        peak_demand: Math.max(...demand),
        peak_date: dates[demand.indexOf(Math.max(...demand))],
        data_points: days * 5,
        products: 5,
        date_range_days: days,
      },
      monthly_trend: Object.entries(
        demand.reduce((acc, d, i) => {
          const m = dates[i].slice(0, 7);
          acc[m] = (acc[m] || 0) + d;
          return acc;
        }, {})
      ).map(([month, demand]) => ({ month, demand })),
      by_product: {
        Electronics: { sum: 45230, mean: 504 },
        Clothing: { sum: 28100, mean: 312 },
        Food: { sum: 89400, mean: 993 },
        Home_Appliances: { sum: 15200, mean: 169 },
        Sports: { sum: 21800, mean: 242 },
      },
      day_of_week_pattern: {
        Monday: 420, Tuesday: 410, Wednesday: 430, Thursday: 460,
        Friday: 520, Saturday: 680, Sunday: 610,
      },
      yearly_comparison: { "2022": 182400, "2023": 198200, "2024": 215600 },
      recent_trend: dates.map((date, i) => ({ date, demand: demand[i] })),
    };
  },

  getForecast(steps = 30) {
    const base = 520;
    const dates = Array.from({ length: steps }, (_, i) => {
      const d = new Date();
      d.setDate(d.getDate() + i + 1);
      return d.toISOString().split("T")[0];
    });
    const predictions = dates.map((_, i) => {
      const trend = base + i * 3;
      const seasonal = 60 * Math.sin((2 * Math.PI * i) / 7);
      return Math.max(0, Math.round(trend + seasonal));
    });
    const rmse = 45;
    return {
      model: "Prophet",
      product: "Electronics",
      steps,
      dates,
      predictions,
      lower_bound: predictions.map(p => Math.max(0, p - 1.96 * rmse)),
      upper_bound: predictions.map(p => p + 1.96 * rmse),
      metrics: { rmse: 45.2, mae: 33.1, mape: 8.4, r2: 0.89 },
      insights: MockData.getInsights(),
      demand_stats: { mean: base, max: base * 1.8, min: base * 0.5, trend: "increasing", change_pct: 12.5 }
    };
  },

  getInsights() {
    return {
      insights: [
        { type: "inventory", priority: "high", title: "📈 Demand Surge Expected (+12.5%)", description: "Forecast indicates demand will increase by 12.5% over next 30 days. Proactively increase purchase orders by 15% to avoid stockouts.", impact: "Prevent lost sales during growth period." },
        { type: "pricing", priority: "medium", title: "Dynamic Pricing Opportunity", description: "Weekend demand consistently 35% higher than weekdays. Implement dynamic pricing to capture margin during peak periods.", impact: "3-7% improvement in revenue per unit sold." },
        { type: "supply_chain", priority: "low", title: "Optimize Reorder Points", description: "With 91.6% forecast accuracy, you can tighten safety stock buffers. EOQ calculation suggests reorder point of 1,200 units.", impact: "Potential 15% reduction in holding costs." },
        { type: "marketing", priority: "medium", title: "Schedule Campaigns Pre-Peak", description: "Run promotions 2 weeks before natural demand peaks to amplify them. Next peak predicted around day 14.", impact: "10-15% higher ROI on marketing spend." },
        { type: "risk", priority: "low", title: "Monitor Q4 Holiday Effect", description: "Historical data shows 2.5x demand spike in December. Start pre-positioning inventory by week 44.", impact: "Avoid stockouts during highest-margin season." }
      ],
      summary: "The Prophet model forecasts rising demand for Electronics over the next 30 days with 8.4% error margin. Immediate inventory preparation is recommended.",
      alert: null
    };
  },
};
