/**
 * Chart Rendering Module
 * ========================
 * WHY: Centralized chart config ensures visual consistency across all charts.
 * HOW: Chart.js 4.x with shared color tokens from CSS variables.
 * REAL-WORLD: Production dashboards abstract chart creation into a Design System.
 */

// ── Color Palette ─────────────────────────────────────────────────────────────

const COLORS = {
  accent:   "#00d4aa",
  accent2:  "#4d7cff",
  accent3:  "#ff6b6b",
  accent4:  "#ffd166",
  accent5:  "#c77dff",
  success:  "#2ecc8a",
  muted:    "rgba(139,149,168,0.5)",
  bg2:      "#171d26",
  bg3:      "#1e2533",
  border:   "#2a3347",
  textSec:  "#8b95a8",
};

const MODELS_COLORS = {
  ARIMA:   COLORS.accent2,
  SARIMA:  COLORS.accent4,
  Prophet: COLORS.accent3,
  LSTM:    COLORS.accent,
};

// Shared Chart.js defaults
Chart.defaults.color = COLORS.textSec;
Chart.defaults.font.family = "'JetBrains Mono', monospace";
Chart.defaults.font.size = 11;
Chart.defaults.plugins.legend.display = false;
Chart.defaults.responsive = true;
Chart.defaults.maintainAspectRatio = false;

const GRID_STYLE = {
  color: COLORS.border,
  drawBorder: false,
  lineWidth: 1,
};

const TICK_STYLE = {
  color: COLORS.textSec,
  font: { size: 10, family: "'JetBrains Mono', monospace" },
};

// Store chart instances for destruction before re-render
const chartInstances = {};

function destroyChart(id) {
  if (chartInstances[id]) {
    chartInstances[id].destroy();
    delete chartInstances[id];
  }
}


// ── Trend Line Chart ──────────────────────────────────────────────────────────

function renderTrendChart(canvasId, data) {
  /**
   * Time series line chart with gradient fill.
   * WHY: Gradient fill communicates volume without cluttering the chart.
   */
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  const chart2d = ctx.getContext("2d");

  // Gradient fill
  const gradient = chart2d.createLinearGradient(0, 0, 0, 300);
  gradient.addColorStop(0, "rgba(0,212,170,0.3)");
  gradient.addColorStop(1, "rgba(0,212,170,0.0)");

  chartInstances[canvasId] = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.dates || data.map(d => d.date),
      datasets: [{
        data: data.demand || data.map(d => d.demand),
        borderColor: COLORS.accent,
        backgroundColor: gradient,
        borderWidth: 2,
        fill: true,
        tension: 0.4,
        pointRadius: 0,
        pointHoverRadius: 5,
        pointHoverBackgroundColor: COLORS.accent,
      }]
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: {
        tooltip: {
          backgroundColor: "#1e2533",
          borderColor: COLORS.border,
          borderWidth: 1,
          padding: 10,
          titleColor: COLORS.accent,
          bodyColor: "#e8edf5",
          callbacks: {
            label: ctx => `Demand: ${ctx.raw.toLocaleString()} units`
          }
        }
      },
      scales: {
        x: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, maxTicksLimit: 8 } },
        y: {
          grid: GRID_STYLE,
          ticks: { ...TICK_STYLE, callback: v => v >= 1000 ? `${(v/1000).toFixed(1)}K` : v }
        }
      }
    }
  });
}


// ── Product Doughnut Chart ────────────────────────────────────────────────────

function renderProductChart(canvasId, productData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = Object.keys(productData);
  const values = labels.map(k => productData[k].sum || productData[k]);
  const bgColors = [COLORS.accent, COLORS.accent2, COLORS.accent3, COLORS.accent4, COLORS.accent5];

  chartInstances[canvasId] = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels,
      datasets: [{ data: values, backgroundColor: bgColors, borderWidth: 0, hoverOffset: 6 }]
    },
    options: {
      plugins: {
        legend: {
          display: true,
          position: "bottom",
          labels: { color: COLORS.textSec, usePointStyle: true, pointStyleWidth: 8, padding: 12, font: { size: 10 } }
        },
        tooltip: {
          backgroundColor: "#1e2533",
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.raw.toLocaleString()} units (${((ctx.raw / values.reduce((a,b)=>a+b,0))*100).toFixed(1)}%)`
          }
        }
      },
      cutout: "68%",
    }
  });
}


// ── Day of Week Bar Chart ─────────────────────────────────────────────────────

function renderDowChart(canvasId, dowData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"];
  const values = days.map(d => dowData[d] || 0);
  const maxVal = Math.max(...values);

  chartInstances[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels: days.map(d => d.slice(0,3)),
      datasets: [{
        data: values,
        backgroundColor: values.map(v =>
          v === maxVal ? COLORS.accent : "rgba(0,212,170,0.25)"
        ),
        borderRadius: 6,
        borderSkipped: false,
      }]
    },
    options: {
      scales: {
        x: { grid: { display: false }, ticks: TICK_STYLE },
        y: { grid: GRID_STYLE, ticks: TICK_STYLE }
      },
      plugins: {
        tooltip: {
          backgroundColor: "#1e2533",
          callbacks: {
            label: ctx => ` Avg Demand: ${Math.round(ctx.raw).toLocaleString()}`
          }
        }
      }
    }
  });
}


// ── Monthly Bar Chart ─────────────────────────────────────────────────────────

function renderMonthlyChart(canvasId, monthlyData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = monthlyData.map(d => d.month || d[0]);
  const values = monthlyData.map(d => d.demand || d[1]);

  chartInstances[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: "rgba(77,124,255,0.5)",
        hoverBackgroundColor: COLORS.accent2,
        borderRadius: 5,
      }]
    },
    options: {
      scales: {
        x: { grid: { display: false }, ticks: { ...TICK_STYLE, maxTicksLimit: 6 } },
        y: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, callback: v => v >= 1000 ? `${(v/1000).toFixed(0)}K` : v } }
      },
      plugins: { tooltip: { backgroundColor: "#1e2533" } }
    }
  });
}


// ── Year-over-Year Chart ──────────────────────────────────────────────────────

function renderYoYChart(canvasId, yoyData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const years = Object.keys(yoyData).sort();
  const values = years.map(y => yoyData[y]);

  chartInstances[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels: years,
      datasets: [{
        data: values,
        backgroundColor: ["rgba(255,107,107,0.5)", "rgba(255,209,102,0.5)", "rgba(0,212,170,0.5)"].slice(0, years.length),
        borderRadius: 6,
      }]
    },
    options: {
      indexAxis: "y",
      scales: {
        x: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, callback: v => `${(v/1000).toFixed(0)}K` } },
        y: { grid: { display: false }, ticks: TICK_STYLE }
      },
      plugins: { tooltip: { backgroundColor: "#1e2533" } }
    }
  });
}


// ── Forecast Chart ────────────────────────────────────────────────────────────

function renderForecastChart(canvasId, actual, forecast) {
  /**
   * The main forecast visualization.
   * Shows: historical actuals + predicted values + 95% confidence band.
   * WHY: Confidence intervals communicate uncertainty to business users.
   */
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  const ctx2d = ctx.getContext("2d");

  // CI band fill
  const ciGradient = ctx2d.createLinearGradient(0, 0, 0, 400);
  ciGradient.addColorStop(0, "rgba(0,212,170,0.2)");
  ciGradient.addColorStop(1, "rgba(0,212,170,0.03)");

  const allLabels = [...(actual.dates || []), ...(forecast.dates || [])];
  const actualValues = (actual.dates || []).map((_, i) => actual.values[i]);
  const forecastValues = [
    ...new Array((actual.dates || []).length).fill(null),
    ...(forecast.predictions || [])
  ];
  const upperBound = [
    ...new Array((actual.dates || []).length).fill(null),
    ...(forecast.upper_bound || [])
  ];
  const lowerBound = [
    ...new Array((actual.dates || []).length).fill(null),
    ...(forecast.lower_bound || [])
  ];

  chartInstances[canvasId] = new Chart(ctx, {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        {
          label: "Actual",
          data: actualValues,
          borderColor: COLORS.accent2,
          backgroundColor: "transparent",
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.3,
        },
        {
          label: "Upper CI",
          data: upperBound,
          borderColor: "transparent",
          backgroundColor: ciGradient,
          fill: "+1",
          pointRadius: 0,
          tension: 0.4,
        },
        {
          label: "Forecast",
          data: forecastValues,
          borderColor: COLORS.accent,
          backgroundColor: "transparent",
          borderWidth: 2.5,
          borderDash: [6, 3],
          pointRadius: 0,
          tension: 0.3,
        },
        {
          label: "Lower CI",
          data: lowerBound,
          borderColor: "transparent",
          backgroundColor: "transparent",
          fill: "-1",
          pointRadius: 0,
          tension: 0.4,
        },
      ]
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: {
        tooltip: {
          backgroundColor: "#1e2533",
          borderColor: "#2a3347",
          borderWidth: 1,
          padding: 12,
          callbacks: {
            label: ctx => {
              if (ctx.dataset.label === "Upper CI" || ctx.dataset.label === "Lower CI") return null;
              const val = ctx.raw;
              if (val === null) return null;
              return ` ${ctx.dataset.label}: ${Math.round(val).toLocaleString()} units`;
            }
          }
        },
        annotation: {
          annotations: {
            splitLine: {
              type: "line",
              xMin: actual.dates?.length - 1,
              xMax: actual.dates?.length - 1,
              borderColor: "rgba(255,255,255,0.2)",
              borderWidth: 1,
              borderDash: [4, 4],
              label: {
                display: true,
                content: "Forecast Start",
                color: "#8b95a8",
                font: { size: 10 },
                position: "start",
              }
            }
          }
        }
      },
      scales: {
        x: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, maxTicksLimit: 10 } },
        y: {
          grid: GRID_STYLE,
          ticks: { ...TICK_STYLE, callback: v => v >= 1000 ? `${(v/1000).toFixed(1)}K` : Math.round(v) }
        }
      }
    }
  });
}


// ── Model Comparison Chart ────────────────────────────────────────────────────

function renderMetricsChart(canvasId, comparisonData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = comparisonData.map(d => d.model);
  const accVals = comparisonData.map(d => d.accuracy);
  const rmseVals = comparisonData.map(d => d.rmse);

  chartInstances[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Accuracy (%)",
          data: accVals,
          backgroundColor: labels.map(l => MODELS_COLORS[l] || COLORS.muted),
          borderRadius: 5,
          yAxisID: "y",
        },
        {
          label: "RMSE",
          data: rmseVals,
          backgroundColor: labels.map(l => (MODELS_COLORS[l] || COLORS.muted) + "80"),
          borderRadius: 5,
          yAxisID: "y2",
        }
      ]
    },
    options: {
      plugins: {
        legend: {
          display: true,
          labels: { color: COLORS.textSec, boxWidth: 12, padding: 16 }
        },
        tooltip: { backgroundColor: "#1e2533" }
      },
      scales: {
        x: { grid: { display: false }, ticks: TICK_STYLE },
        y: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, callback: v => `${v}%` }, title: { display: true, text: "Accuracy", color: COLORS.textSec } },
        y2: {
          position: "right",
          grid: { display: false },
          ticks: TICK_STYLE,
          title: { display: true, text: "RMSE", color: COLORS.textSec }
        }
      }
    }
  });
}

function renderEvaluationChart(canvasId, evaluation) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  chartInstances[canvasId] = new Chart(ctx, {
    type: "line",
    data: {
      labels: evaluation.dates || [],
      datasets: [
        {
          label: "Actual",
          data: evaluation.actual || [],
          borderColor: COLORS.accent2,
          backgroundColor: "transparent",
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.2
        },
        {
          label: "Predicted",
          data: evaluation.predicted || [],
          borderColor: COLORS.accent,
          backgroundColor: "transparent",
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.2,
          borderDash: [5, 3]
        }
      ]
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: true, labels: { color: COLORS.textSec } }
      },
      scales: {
        x: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, maxTicksLimit: 8 } },
        y: { grid: GRID_STYLE, ticks: TICK_STYLE }
      }
    }
  });
}


// ── Decomposition Chart ────────────────────────────────────────────────────────

function renderDecompChart(canvasId, decompData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  const total = (decompData.dates || []).length;
  const maxPoints = 220;
  const step = Math.max(1, Math.ceil(total / maxPoints));
  const sampled = (arr = []) => arr.filter((_, idx) => idx % step === 0);
  const labels = sampled(decompData.dates || []);

  chartInstances[canvasId] = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Observed", data: sampled(decompData.observed), borderColor: COLORS.accent2, borderWidth: 1.8, pointRadius: 0, tension: 0.22, yAxisID: "y" },
        { label: "Trend", data: sampled(decompData.trend), borderColor: COLORS.accent, borderWidth: 2.8, pointRadius: 0, tension: 0.18, yAxisID: "y" },
        { label: "Seasonal", data: sampled(decompData.seasonal), borderColor: COLORS.accent4, borderWidth: 1.6, pointRadius: 0, tension: 0.2, borderDash: [4, 2], yAxisID: "yDelta" },
        { label: "Residual", data: sampled(decompData.residual), borderColor: COLORS.muted, borderWidth: 1.2, pointRadius: 0, tension: 0.15, yAxisID: "yDelta" },
      ]
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          display: true,
          labels: { color: COLORS.textSec, boxWidth: 10, padding: 16, font: { size: 10 } }
        }
      },
      scales: {
        x: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, maxTicksLimit: 10 } },
        y: { grid: GRID_STYLE, ticks: TICK_STYLE, title: { display: true, text: "Observed / Trend", color: COLORS.textSec } },
        yDelta: { position: "right", grid: { display: false }, ticks: TICK_STYLE, title: { display: true, text: "Seasonal / Residual", color: COLORS.textSec } }
      }
    }
  });
}


// ── Histogram ─────────────────────────────────────────────────────────────────

function renderHistogram(canvasId, values, bins = 20) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  // Compute histogram bins
  const min = Math.min(...values), max = Math.max(...values);
  const binSize = (max - min) / bins;
  const counts = new Array(bins).fill(0);
  const labels = [];

  for (let i = 0; i < bins; i++) {
    labels.push(Math.round(min + i * binSize).toLocaleString());
  }
  values.forEach(v => {
    const idx = Math.min(Math.floor((v - min) / binSize), bins - 1);
    counts[idx]++;
  });

  chartInstances[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: counts,
        backgroundColor: "rgba(0,212,170,0.4)",
        hoverBackgroundColor: COLORS.accent,
        borderRadius: 3,
        barPercentage: 0.98,
        categoryPercentage: 1,
      }]
    },
    options: {
      scales: {
        x: { grid: { display: false }, ticks: { ...TICK_STYLE, maxTicksLimit: 6 } },
        y: { grid: GRID_STYLE, ticks: TICK_STYLE, title: { display: true, text: "Frequency", color: COLORS.textSec } }
      }
    }
  });
}


// ── Promotions Impact Chart ────────────────────────────────────────────────────

function renderPromoChart(canvasId, promoData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = Object.keys(promoData).map(k => k === "0" ? "No Promotion" : "With Promotion");
  const values = Object.values(promoData);

  chartInstances[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: [COLORS.muted, COLORS.accent],
        borderRadius: 8,
        maxBarThickness: 80,
      }]
    },
    options: {
      scales: {
        x: { grid: { display: false }, ticks: TICK_STYLE },
        y: { grid: GRID_STYLE, ticks: { ...TICK_STYLE, callback: v => Math.round(v) } }
      },
      plugins: {
        tooltip: {
          callbacks: {
            label: ctx => ` Avg Demand: ${Math.round(ctx.raw).toLocaleString()} units`
          }
        }
      }
    }
  });
}
