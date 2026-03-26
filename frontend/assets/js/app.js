/**
 * app.js — Main Application Controller
 * ======================================
 * Central SPA router and page orchestrator.
 * Manages navigation, state, data fetching,
 * and wires all UI components together.
 */

/* =============================================
   GLOBAL APP STATE
   ============================================= */
const AppState = {
  currentPage: 'dashboard',
  currentUser: null,
  datasets: [],
  activeJobId: null,
  activeJobPoller: null,
  forecasts: [],
  selectedDatasetId: null,
  demoMode: false,
  notifications: [],
  lastInsights: null,
};

/* =============================================
   ROUTER — maps page names → render functions
   ============================================= */
const Router = {
  routes: {
    dashboard:  renderDashboard,
    upload:     renderUpload,
    train:      renderTrain,
    forecast:   renderForecasts,
    analytics:  renderAnalytics,
    insights:   renderInsights,
  },

  navigate(page) {
    if (!Router.routes[page]) page = 'dashboard';

    // Admin guard
    if (page === 'admin' && AppState.currentUser?.role !== 'admin') {
      showNotification('Access denied — Admin only', 'error');
      return;
    }

    AppState.currentPage = page;
    window.location.hash = page;

    // Update nav highlighting
    document.querySelectorAll('.nav-item').forEach(el => {
      el.classList.toggle('active', el.dataset.page === page);
    });

    // Toggle pages
    document.querySelectorAll('.page').forEach(el => {
      el.classList.add('hidden');
      el.classList.remove('active');
    });
    const targetPage = document.getElementById(`page-${page}`);
    if (targetPage) {
      targetPage.classList.remove('hidden');
      targetPage.classList.add('active');
    }

    // Trigger page logic
    setTimeout(() => Router.routes[page](), 80);
  },

  init() {
    const hash = window.location.hash.replace('#', '') || 'dashboard';
    Router.navigate(hash);
  }
};

/* helper used globally in index.html onclick */
function navigateTo(page) { Router.navigate(page); }

/* =============================================
   NOTIFICATION SYSTEM
   ============================================= */
function showNotification(message, type = 'info', duration = 4000) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  const colors = { success: '#2ecc8a', error: '#e05252', warning: '#f0a500', info: '#4d7cff' };
  toast.textContent = message;
  toast.style.background = colors[type] || colors.info;
  toast.classList.remove('hidden');
  toast.style.opacity = '1';
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.classList.add('hidden'), 300);
  }, duration);
}

/* =============================================
   AUTHENTICATION BOOTSTRAP
   ============================================= */
async function bootstrapAuth() {
  const token = Auth.getToken();
  if (!token) { showAuthScreen(); return; }
  try {
    const user = await AuthAPI.getMe();
    AppState.currentUser = user;
    showAppScreen(user);
  } catch {
    Auth.clearSession();
    showAuthScreen();
  }
}

function showAuthScreen() {
  document.getElementById('auth-screen').classList.remove('hidden');
  document.getElementById('app').classList.add('hidden');
  initAuthForms();
}

function showAppScreen(user) {
  document.getElementById('auth-screen').classList.add('hidden');
  document.getElementById('app').classList.remove('hidden');

  // Populate user chip
  const nameEl = document.getElementById('user-name');
  const roleEl = document.getElementById('user-role');
  const avatarEl = document.getElementById('user-avatar');
  if (nameEl) nameEl.textContent = user.full_name || user.email;
  if (roleEl) roleEl.textContent = (user.role || 'user').toUpperCase();
  if (avatarEl) avatarEl.textContent = (user.full_name || user.email).charAt(0).toUpperCase();

  // Wire nav clicks
  document.querySelectorAll('.nav-item[data-page]').forEach(el => {
    el.onclick = () => Router.navigate(el.dataset.page);
  });

  // Wire logout
  document.getElementById('logout-btn').onclick = handleLogout;

  // Wire refresh
  document.getElementById('refresh-btn').onclick = () => Router.navigate(AppState.currentPage);

  Router.init();
}

/* =============================================
   AUTH FORMS
   ============================================= */
function initAuthForms() {
  // Tab switching
  document.querySelectorAll('.auth-tab').forEach(tab => {
    tab.onclick = () => {
      document.querySelectorAll('.auth-tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.auth-form').forEach(f => f.classList.remove('active'));
      tab.classList.add('active');
      const formId = tab.dataset.tab + '-form';
      document.getElementById(formId)?.classList.add('active');
    };
  });

  // Login
  const loginForm = document.getElementById('login-form');
  if (loginForm) {
    loginForm.onsubmit = async (e) => {
      e.preventDefault();
      const btn = loginForm.querySelector('button[type=submit]');
      const email = document.getElementById('login-email').value;
      const password = document.getElementById('login-password').value;
      btn.disabled = true;
      try {
        const data = await AuthAPI.login(email, password);
        AppState.currentUser = data.user;
        showAppScreen(data.user);
        showNotification(`Welcome back, ${data.user.full_name || 'User'}!`, 'success');
      } catch (err) {
        showNotification(err.message || 'Login failed', 'error');
      } finally { btn.disabled = false; }
    };
  }

  // Register
  const regForm = document.getElementById('register-form');
  if (regForm) {
    regForm.onsubmit = async (e) => {
      e.preventDefault();
      const btn = regForm.querySelector('button[type=submit]');
      const payload = {
        username: document.getElementById('reg-username').value,
        full_name: document.getElementById('reg-fullname')?.value || '',
        email: document.getElementById('reg-email').value,
        password: document.getElementById('reg-password').value,
        company: document.getElementById('reg-company')?.value || '',
      };
      btn.disabled = true;
      try {
        const data = await AuthAPI.register(payload);
        AppState.currentUser = data.user;
        showAppScreen(data.user);
        showNotification('Account created! Welcome aboard 🎉', 'success');
      } catch (err) {
        showNotification(err.message || 'Registration failed', 'error');
      } finally { btn.disabled = false; }
    };
  }
}

function handleLogout() {
  Auth.clearSession();
  AppState.currentUser = null;
  AppState.currentPage = 'dashboard';
  showAuthScreen();
  showNotification('Logged out successfully', 'info');
}

/* =============================================
   PAGE: DASHBOARD
   KPI cards + overview charts
   ============================================= */
async function renderDashboard() {
  // Populate the dataset selector at the top
  await populateDashboardSelector();

  // If a dataset is already selected, auto-build
  if (AppState.selectedDatasetId) {
    await buildDashboard();
  } else {
    // Show empty state until user picks a dataset
    document.getElementById('dashboard-empty')?.classList.remove('hidden');
  }
}

async function populateDashboardSelector() {
  const sel = document.getElementById('dashboard-dataset-select');
  if (!sel) return;
  try {
    const datasets = await DatasetAPI.list();
    AppState.datasets = datasets;

    sel.innerHTML = '<option value="">— Choose a dataset —</option>';
    datasets.forEach(d => {
      const opt = document.createElement('option');
      opt.value = d.id;
      opt.textContent = d.name;
      if (d.id == AppState.selectedDatasetId) opt.selected = true;
      sel.appendChild(opt);
    });

    // Update meta text when selection changes
    sel.onchange = () => {
      AppState.selectedDatasetId = sel.value || null;
      updateDsMetaText(datasets, sel.value);
    };

    // Set initial meta text
    updateDsMetaText(datasets, AppState.selectedDatasetId);

    // API status
    const apiDot = document.getElementById('api-status');
    if (apiDot) { apiDot.style.background = 'var(--success)'; apiDot.title = 'API Online'; }
  } catch {
    const apiDot = document.getElementById('api-status');
    if (apiDot) { apiDot.style.background = 'var(--danger)'; apiDot.title = 'API Offline'; }
  }
}

function updateDsMetaText(datasets, dsId) {
  const el = document.getElementById('ds-meta-text');
  if (!el) return;
  const ds = datasets.find(d => d.id == dsId);
  if (!ds) { el.textContent = ''; return; }
  const rows = (ds.row_count || 0).toLocaleString();
  const range = ds.date_range?.start ? `${ds.date_range.start} → ${ds.date_range.end}` : 'No date range';
  el.textContent = `${rows} rows · ${range}`;
}

async function buildDashboard() {
  const sel = document.getElementById('dashboard-dataset-select');
  const dsId = sel?.value || AppState.selectedDatasetId;

  if (!dsId) {
    showNotification('Please select a dataset first', 'warning');
    return;
  }

  AppState.selectedDatasetId = dsId;

  // Update selector to reflect chosen value
  if (sel) sel.value = dsId;

  // Update meta text
  updateDsMetaText(AppState.datasets, dsId);

  // Button loading state
  const btn = document.getElementById('build-dashboard-btn');
  if (btn) { btn.disabled = true; btn.innerHTML = '<span style="display:inline-block;animation:spin 0.8s linear infinite">⏳</span> Building…'; }

  // Hide empty state
  document.getElementById('dashboard-empty')?.classList.add('hidden');

  try {
    const data = await AnalyticsAPI.getDashboard(dsId);
    const ds = AppState.datasets.find(d => d.id == dsId);
    const dsName = ds?.name || 'Dataset';
    const dateRange = ds?.date_range?.start
      ? `${ds.date_range.start} → ${ds.date_range.end}`
      : `Last ${data.kpis?.date_range_days || '—'} days`;

    // KPI Cards — with dataset context
    setEl('kpi-total-val', formatNumber(data.kpis.total_demand));
    setEl('kpi-total-change', dateRange);
    setEl('kpi-avg-val', Math.round(data.kpis.avg_daily_demand));
    setEl('kpi-avg-change', `${data.kpis.data_points} data points`);
    setEl('kpi-products-val', data.kpis.products);
    setEl('kpi-products-change', `in "${dsName}"`);

    // Dynamic chart titles based on dataset
    const products = data.by_product ? Object.keys(data.by_product) : [];
    const productLabel = products.length === 1 ? products[0] : `${products.length} categories`;
    setEl('chart-title-trend', `Demand Trend — ${dsName}`);
    setEl('chart-title-product', `By Product Category (${productLabel})`);
    setEl('chart-title-dow', `Day-of-Week Pattern — ${dsName}`);
    setEl('chart-title-monthly', `Monthly Volume — ${dsName}`);
    setEl('chart-title-yoy', `Year-over-Year — ${dsName}`);

    // Product filter for trend chart
    const trendSel = document.getElementById('trend-product-select');
    if (trendSel) {
      trendSel.innerHTML = '<option value="">All Products</option>';
      products.forEach(p => {
        const opt = document.createElement('option');
        opt.value = p; opt.textContent = p.replace(/_/g, ' ');
        trendSel.appendChild(opt);
      });
      trendSel.onchange = () => {
        const filtered = trendSel.value
          ? (data.recent_trend || []).filter(d => d.product === trendSel.value || !d.product)
          : (data.recent_trend || []);
        renderTrendChart('trend-chart', filtered.length ? filtered : (data.recent_trend || []));
        setEl('chart-title-trend', trendSel.value
          ? `Demand Trend — ${trendSel.value.replace(/_/g,' ')} (${dsName})`
          : `Demand Trend — ${dsName}`);
      };
    }

    // Render all charts
    renderTrendChart('trend-chart', data.recent_trend || []);
    renderProductChart('product-chart', data.by_product || {});
    renderDowChart('dow-chart', data.day_of_week_pattern || {});
    renderMonthlyChart('monthly-chart', data.monthly_trend || []);
    renderYoYChart('yoy-chart', data.yearly_comparison || {});

    showNotification(`Dashboard built for "${dsName}"`, 'success');

  } catch (err) {
    console.error('Dashboard build error:', err);
    showNotification('Could not load data — showing demo', 'warning');

    // Fallback to mock data
    const mock = MockData.getDashboard();
    setEl('kpi-total-val', formatNumber(mock.kpis.total_demand));
    setEl('kpi-total-change', `Last ${mock.kpis.date_range_days} days`);
    setEl('kpi-avg-val', Math.round(mock.kpis.avg_daily_demand));
    setEl('kpi-avg-change', `${mock.kpis.data_points} data points`);
    setEl('kpi-products-val', mock.kpis.products);
    setEl('chart-title-trend', 'Demand Trend (Demo)');
    setEl('chart-title-product', 'By Product Category (Demo)');
    setEl('chart-title-dow', 'Day-of-Week Pattern (Demo)');
    setEl('chart-title-monthly', 'Monthly Volume (Demo)');
    setEl('chart-title-yoy', 'Year-over-Year (Demo)');
    renderTrendChart('trend-chart', mock.recent_trend);
    renderProductChart('product-chart', mock.by_product);
    renderDowChart('dow-chart', mock.day_of_week_pattern);
    renderMonthlyChart('monthly-chart', mock.monthly_trend);
    renderYoYChart('yoy-chart', mock.yearly_comparison);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<svg width="15" height="15" viewBox="0 0 20 20"><polygon points="4,3 17,10 4,17" fill="currentColor"/></svg> Build Dashboard';
    }
  }
}

/* =============================================
   PAGE: UPLOAD DATA
   ============================================= */
async function renderUpload() {
  // Wire drag-drop zone
  const zone = document.getElementById('upload-zone');
  if (zone) {
    zone.onclick = () => document.getElementById('file-input')?.click();
    ['dragenter','dragover'].forEach(ev => {
      zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add('drag-over'); });
    });
    ['dragleave','drop'].forEach(ev => {
      zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove('drag-over'); });
    });
    zone.addEventListener('drop', e => {
      const file = e.dataTransfer.files[0];
      if (file) handleFileUpload(file);
    });
  }

  // Wire file input
  const fileInput = document.getElementById('file-input');
  if (fileInput) {
    fileInput.onchange = (e) => {
      if (e.target.files[0]) handleFileUpload(e.target.files[0]);
    };
  }

  // Wire sample dataset button
  const sampleBtn = document.getElementById('load-sample-btn');
  if (sampleBtn) {
    sampleBtn.onclick = async () => {
      sampleBtn.disabled = true;
      sampleBtn.textContent = '⏳ Loading sample…';
      try {
        // Download and re-upload the sample csv
        const resp = await fetch(`${API_BASE}/api/datasets/sample`);
        const blob = await resp.blob();
        const file = new File([blob], 'sample_demand.csv', { type: 'text/csv' });
        await handleFileUpload(file);
      } catch (err) {
        showNotification('Could not load sample dataset: ' + err.message, 'error');
      } finally {
        sampleBtn.disabled = false;
        sampleBtn.textContent = '📦 Load Sample Dataset';
      }
    };
  }

  // Load datasets list
  await refreshDatasetsList();
}

async function handleFileUpload(file) {
  if (!file.name.match(/\.(csv|xlsx?)$/i)) {
    showNotification('Please upload a CSV or Excel file', 'error');
    return;
  }

  const progress = document.getElementById('upload-progress');
  const fill = document.getElementById('progress-fill');
  const label = document.getElementById('progress-label');

  if (progress) progress.classList.remove('hidden');
  if (fill) fill.style.width = '10%';
  if (label) label.textContent = `Uploading ${file.name}…`;

  // Fake progress
  let pct = 10;
  const ticker = setInterval(() => {
    pct = Math.min(pct + Math.random() * 15, 85);
    if (fill) fill.style.width = `${pct}%`;
  }, 300);

  try {
    const result = await DatasetAPI.upload(file);
    clearInterval(ticker);

    if (fill) fill.style.width = '100%';
    if (label) label.textContent = '✅ Upload complete!';

    AppState.selectedDatasetId = result.dataset_id;

    // Show result section
    const resultSection = document.getElementById('upload-result');
    if (resultSection) {
      resultSection.classList.remove('hidden');
      setEl('result-filename', file.name);
      setEl('result-rows', `${result.rows.toLocaleString()} rows`);

      // Preview stats
      const statsEl = document.getElementById('preview-stats');
      if (statsEl) {
        const dateLabel = result.has_date_column
          ? `${result.date_range?.start || '—'} → ${result.date_range?.end || '—'}`
          : 'No date column (synthetic timeline)';
        const quality = result.data_quality || {};
        statsEl.innerHTML = `
          <div class="stat-item"><span class="stat-label">Rows</span><span class="stat-val">${result.rows.toLocaleString()}</span></div>
          <div class="stat-item"><span class="stat-label">Columns</span><span class="stat-val">${result.columns.length}</span></div>
          <div class="stat-item"><span class="stat-label">Products</span><span class="stat-val">${result.products.length}</span></div>
          <div class="stat-item"><span class="stat-label">Date Range</span><span class="stat-val">${dateLabel}</span></div>
          <div class="stat-item"><span class="stat-label">Missing Cells</span><span class="stat-val">${(quality.missing_cells || 0).toLocaleString()}</span></div>
          <div class="stat-item"><span class="stat-label">Duplicate Rows</span><span class="stat-val">${(quality.duplicate_rows || 0).toLocaleString()}</span></div>
        `;
      }

      // Preview table
      try {
        const preview = await DatasetAPI.preview(result.dataset_id, 10);
        renderQualitySummary('analytics-quality', preview.data_quality || result.data_quality, preview.has_date_column);
        const previewTable = document.getElementById('preview-table');
        if (previewTable && preview.preview?.length) {
          const cols = preview.columns;
          previewTable.innerHTML = `
            <thead><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead>
            <tbody>${preview.preview.slice(0, 10).map(row =>
              `<tr>${cols.map(c => `<td>${row[c] ?? '—'}</td>`).join('')}</tr>`
            ).join('')}</tbody>
          `;
        }
      } catch {}
    }

    // Wire "Train Models" button
    const goTrainBtn = document.getElementById('go-train-btn');
    if (goTrainBtn) goTrainBtn.onclick = () => Router.navigate('train');

    showNotification(`"${file.name}" uploaded — ${result.rows.toLocaleString()} rows, ${result.products.length} products`, 'success');
    await refreshDatasetsList();

  } catch (err) {
    clearInterval(ticker);
    if (fill) fill.style.width = '0%';
    if (label) label.textContent = '❌ Upload failed: ' + err.message;
    showNotification('Upload failed: ' + err.message, 'error');
  }
}

async function refreshDatasetsList() {
  const container = document.getElementById('datasets-list');
  if (!container) return;

  try {
    const datasets = await DatasetAPI.list();
    AppState.datasets = datasets;

    if (!datasets.length) {
      container.innerHTML = '<p class="empty-state" style="text-align:center;color:var(--text-muted);padding:24px;">No datasets uploaded yet</p>';
      return;
    }

    container.innerHTML = datasets.map(d => `
      <div class="chart-card" style="cursor:pointer" onclick="AppState.selectedDatasetId=${d.id}; Router.navigate('train');">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
          <strong>${d.name}</strong>
          <span class="result-badge">${(d.row_count || 0).toLocaleString()} rows</span>
        </div>
        <div style="font-size:0.78rem;color:var(--text-muted);font-family:var(--font-mono);">
          ${d.date_range?.start || '—'} → ${d.date_range?.end || '—'}
        </div>
        <div style="font-size:0.78rem;color:var(--text-secondary);margin-top:4px;">
          ${d.file_size_mb || 0} MB · Uploaded ${formatDate(d.uploaded_at)}
        </div>
      </div>
    `).join('');
  } catch {
    container.innerHTML = '<p class="empty-state" style="text-align:center;color:var(--text-muted);">Could not load datasets</p>';
  }
}

/* =============================================
   PAGE: TRAIN MODELS
   ============================================= */
async function renderTrain() {
  // Populate dataset dropdown
  const sel = document.getElementById('train-dataset-select');
  if (sel) {
    try {
      const datasets = await DatasetAPI.list();
      AppState.datasets = datasets;
      sel.innerHTML = '<option value="">— Select dataset —</option>';
      datasets.forEach(d => {
        const opt = document.createElement('option');
        opt.value = d.id; opt.textContent = d.name;
        if (d.id == AppState.selectedDatasetId) opt.selected = true;
        sel.appendChild(opt);
      });
      sel.onchange = () => populateProductsForTraining(sel.value);
      if (AppState.selectedDatasetId) populateProductsForTraining(AppState.selectedDatasetId);
    } catch {}
  }

  // Wire start button
  const btn = document.getElementById('start-train-btn');
  if (btn) btn.onclick = startTraining;
}

async function populateProductsForTraining(datasetId) {
  const sel = document.getElementById('train-product-select');
  if (!sel) return;
  sel.innerHTML = '<option value="all">All Products</option>';
  try {
    const ds = AppState.datasets.find(d => d.id == datasetId);
    const products = ds?.products || [];
    // products might be a JSON string
    const list = typeof products === 'string' ? JSON.parse(products) : products;
    list.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p; opt.textContent = p.replace(/_/g, ' ');
      sel.appendChild(opt);
    });
  } catch {}
}

async function startTraining() {
  const datasetId = document.getElementById('train-dataset-select')?.value;
  if (!datasetId) { showNotification('Please select a dataset first', 'warning'); return; }

  const product = document.getElementById('train-product-select')?.value || 'all';
  const selectedModel = document.getElementById('train-model-select')?.value || 'ARIMA';
  const checkedModels = [selectedModel];
  showSelectedTrainingModel(selectedModel);

  // Use the first selected product if "all"
  let trainProduct = product;
  if (trainProduct === 'all') {
    const sel = document.getElementById('train-product-select');
    trainProduct = sel?.options[1]?.value || 'Electronics';
  }

  const btn = document.getElementById('start-train-btn');
  btn.disabled = true; btn.innerHTML = '⏳ Starting…';

  // Show progress section
  const progressSection = document.getElementById('training-progress-section');
  if (progressSection) progressSection.classList.remove('hidden');

  try {
    const result = await ModelAPI.startTraining(datasetId, trainProduct, checkedModels);
    AppState.activeJobId = result.job_id;

    setEl('training-job-id', `Job: ${result.job_id}`);
    setEl('training-status-text', 'Training in progress…');

    // Poll for completion
    pollTrainingStatus(result.job_id, checkedModels);

  } catch (err) {
    showNotification('Training failed to start: ' + err.message, 'error');
    btn.disabled = false; btn.innerHTML = 'Start Training All Models';
  }
}

function pollTrainingStatus(jobId, models) {
  if (AppState.activeJobPoller) clearInterval(AppState.activeJobPoller);

  AppState.activeJobPoller = setInterval(async () => {
    try {
      const status = await ModelAPI.getStatus(jobId);

      setEl('training-status-text', `Status: ${status.status}`);

      // Update model progress items
      models.forEach(m => {
        const item = document.querySelector(`.model-prog-item[data-model="${m}"]`);
        if (!item) return;
        const fillEl = item.querySelector('.prog-fill');
        const statusEl = item.querySelector('.prog-status');
        if (status.status === 'completed') {
          if (fillEl) fillEl.style.width = '100%';
          if (statusEl) statusEl.textContent = '✅ Done';
        } else if (status.status === 'training') {
          if (fillEl) fillEl.style.width = '60%';
          if (statusEl) statusEl.textContent = 'Training…';
        }
      });

      if (status.status === 'completed') {
        clearInterval(AppState.activeJobPoller);
        AppState.activeJobPoller = null;
        onTrainingComplete(status);
      } else if (status.status === 'failed') {
        clearInterval(AppState.activeJobPoller);
        AppState.activeJobPoller = null;
        // Stop spinner
        const spinner = document.getElementById('training-spinner');
        if (spinner) spinner.style.display = 'none';
        setEl('training-status-text', '❌ Training failed: ' + (status.error || 'Unknown error'));
        showNotification('Training failed', 'error');
        document.getElementById('start-train-btn').disabled = false;
        document.getElementById('start-train-btn').innerHTML = 'Start Training All Models';
      }
    } catch {}
  }, 3000);
}

function showSelectedTrainingModel(modelName) {
  const grid = document.getElementById('model-progress-grid');
  if (!grid) return;
  const key = (modelName || 'ARIMA').toUpperCase().replace(/\s+/g, '_');
  const cssClass = modelName.toLowerCase().replace(/\s+/g, '');
  grid.innerHTML = `
    <div class="model-prog-item" data-model="${modelName}">
      <span class="model-tag ${cssClass}">${key}</span>
      <div class="prog-bar"><div class="prog-fill"></div></div>
      <span class="prog-status">Queued</span>
    </div>
  `;
}

function onTrainingComplete(status) {
  // Stop spinner animation
  const spinner = document.getElementById('training-spinner');
  if (spinner) spinner.innerHTML = '<div style="font-size:2rem">✅</div>';

  setEl('training-status-text', '✅ Training completed!');
  showNotification(`Training complete! Best model: ${status.best_model || 'N/A'}`, 'success');

  // Show results section
  const resultsSection = document.getElementById('training-results-section');
  if (resultsSection) resultsSection.classList.remove('hidden');

  setEl('best-model-badge', `🏆 Best: ${status.best_model || 'N/A'}`);

  // Fill comparison table — comparison is an ARRAY of objects [{model, rmse, mae, mape, r2}, ...]
  const tbody = document.getElementById('comparison-tbody');
  const comparison = status.comparison || [];

  if (tbody && comparison.length) {
    tbody.innerHTML = comparison.map(item => `
      <tr class="${item.model === status.best_model ? 'row-best' : ''}">
        <td><span class="model-tag ${item.model.toLowerCase()}">${item.model}</span></td>
        <td>${item.accuracy?.toFixed(2) ?? '—'}%</td>
        <td>${item.mse?.toFixed(2) ?? '—'}</td>
        <td>${item.mae?.toFixed(2) ?? '—'}</td>
        <td>${item.rmse?.toFixed(2) ?? '—'}</td>
        <td>${item.model === status.best_model ? '<strong style="color:var(--accent)">★ Best</strong>' : 'Trained'}</td>
      </tr>
    `).join('');

    // Metrics bar chart — already in array format
    renderMetricsChart('metrics-chart', comparison);
  }

  // Model evaluation chart: actual vs predicted on test set.
  if (status.evaluation?.dates?.length && status.evaluation?.actual?.length && status.evaluation?.predicted?.length) {
    renderEvaluationChart('evaluation-chart', status.evaluation);
  }

  // Training cleaning summary for user visibility.
  if (status.cleaning_report) {
    const c = status.cleaning_report;
    showNotification(
      `Data cleaned: ${c.duplicates_removed || 0} duplicates removed, ${c.nulls_filled || 0} nulls handled`,
      'info',
      6000
    );
  }

  // Wire "Go to Forecast" button
  const goBtn = document.getElementById('go-forecast-btn');
  if (goBtn) goBtn.onclick = () => Router.navigate('forecast');

  document.getElementById('start-train-btn').disabled = false;
  document.getElementById('start-train-btn').innerHTML = 'Start Training All Models';
}

/* =============================================
   PAGE: FORECASTS
   ============================================= */
async function renderForecasts() {
  // Wire horizon buttons
  document.querySelectorAll('.horizon-btn').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('.horizon-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    };
  });

  // Wire forecast button
  const runBtn = document.getElementById('run-forecast-btn');
  if (runBtn) runBtn.onclick = runForecast;
}

async function runForecast() {
  if (!AppState.activeJobId) {
    showNotification('Please train a model first', 'warning');
    return;
  }

  const steps = parseInt(document.querySelector('.horizon-btn.active')?.dataset.days || '30');
  const modelOverride = document.getElementById('forecast-model-select')?.value || null;

  const product = document.getElementById('train-product-select')?.value || 'Electronics';
  let forecastProduct = product === 'all' ? 'Electronics' : product;

  const btn = document.getElementById('run-forecast-btn');
  btn.disabled = true; btn.textContent = '⏳ Forecasting…';

  try {
    const result = await ForecastAPI.generate(
      AppState.activeJobId, forecastProduct, steps, modelOverride || undefined
    );

    // Show forecast section
    document.getElementById('forecast-chart-section')?.classList.remove('hidden');
    document.getElementById('forecast-empty')?.classList.add('hidden');

    setEl('forecast-chart-title', `${steps}-Day Demand Forecast (${result.model || 'Auto'})`);

    // Chart
    const actual = result.demand_stats ? [] : [];
    renderForecastChart('forecast-chart', actual, result);

    // Forecast stats
    const statsGrid = document.getElementById('forecast-stats-grid');
    if (statsGrid && result.metrics) {
      statsGrid.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">MODEL</div><div class="kpi-value" style="font-size:1.2rem">${result.model}</div></div>
        <div class="kpi-card"><div class="kpi-label">RMSE</div><div class="kpi-value" style="font-size:1.2rem">${result.metrics.rmse?.toFixed(2) || '—'}</div></div>
        <div class="kpi-card"><div class="kpi-label">MAPE</div><div class="kpi-value accent" style="font-size:1.2rem">${result.metrics.mape?.toFixed(2) || '—'}%</div></div>
        <div class="kpi-card"><div class="kpi-label">R²</div><div class="kpi-value" style="font-size:1.2rem">${result.metrics.r2?.toFixed(3) || '—'}</div></div>
      `;
    }

    // Forecast table
    const tbody = document.getElementById('forecast-tbody');
    if (tbody && result.dates && result.predictions) {
      const avg = result.predictions.reduce((a, b) => a + b, 0) / result.predictions.length;
      tbody.innerHTML = result.dates.map((date, i) => {
        const pred = result.predictions[i];
        const lower = result.lower_bound?.[i] || pred * 0.85;
        const upper = result.upper_bound?.[i] || pred * 1.15;
        const vs = ((pred - avg) / avg * 100).toFixed(1);
        return `
          <tr>
            <td>${date}</td>
            <td><strong>${Math.round(pred)}</strong></td>
            <td class="text-muted">${Math.round(lower)}</td>
            <td class="text-muted">${Math.round(upper)}</td>
            <td class="${vs > 0 ? 'kpi-change positive' : 'kpi-change negative'}">${vs > 0 ? '+' : ''}${vs}%</td>
          </tr>
        `;
      }).join('');
    }

    showNotification(`Forecast generated with ${result.model} model`, 'success');

    // Store insights for AI Insights page
    if (result.insights) {
      AppState.lastInsights = result.insights;
    }

  } catch (err) {
    showNotification('Forecast failed: ' + err.message, 'error');
  } finally {
    btn.disabled = false; btn.textContent = 'Generate Forecast';
  }
}

/* =============================================
   PAGE: ANALYTICS
   ============================================= */
async function renderAnalytics() {
  const sel = document.getElementById('analytics-dataset-select');
  if (sel) {
    try {
      const datasets = await DatasetAPI.list();
      AppState.datasets = datasets;
      sel.innerHTML = '<option value="">— Select dataset —</option>';
      datasets.forEach(d => {
        const opt = document.createElement('option');
        opt.value = d.id; opt.textContent = d.name;
        if (d.id == AppState.selectedDatasetId) opt.selected = true;
        sel.appendChild(opt);
      });
    } catch {}
  }

  // Wire analyze button
  const btn = document.getElementById('load-analytics-btn');
  if (btn) btn.onclick = loadAnalytics;

  // Auto-load if dataset selected
  if (AppState.selectedDatasetId) loadAnalytics();
}

async function loadAnalytics() {
  const datasetId = document.getElementById('analytics-dataset-select')?.value || AppState.selectedDatasetId;
  if (!datasetId) { showNotification('Select a dataset first', 'warning'); return; }

  const product = document.getElementById('analytics-product-select')?.value || null;

  try {
    const data = await AnalyticsAPI.getSeasonality(datasetId, product);
    const dashboard = await AnalyticsAPI.getDashboard(datasetId);
    renderQualitySummary('analytics-quality', dashboard.data_quality, dashboard.kpis?.has_date_column);

    // Decomposition chart
    if (data.dates && data.observed) {
      renderDecompChart('decomp-chart', data);
    }

    // Histogram of demand values
    if (data.observed) {
      renderHistogram('hist-chart', data.observed);
    }

    // Promotion impact
    if (dashboard.promotions_effect) {
      renderPromoChart('promo-chart', dashboard.promotions_effect);
    }

    showNotification('Analytics loaded successfully', 'success');
  } catch (err) {
    showNotification('Failed to load analytics: ' + err.message, 'error');
  }
}

function renderQualitySummary(containerId, quality, hasDateColumn = true) {
  const container = document.getElementById(containerId);
  if (!container || !quality) return;

  const metrics = [
    { label: 'Date Column', value: hasDateColumn ? 'Detected' : 'Not Found' },
    { label: 'Missing Cells', value: (quality.missing_cells || 0).toLocaleString() },
    { label: 'Rows With Null', value: (quality.rows_with_any_null || 0).toLocaleString() },
    { label: 'Duplicate Rows', value: (quality.duplicate_rows || 0).toLocaleString() },
    { label: 'Columns With Nulls', value: (quality.columns_with_nulls || 0).toLocaleString() },
    { label: 'Negative Demand Rows', value: (quality.negative_demand_rows || 0).toLocaleString() },
  ];

  container.classList.remove('hidden');
  container.innerHTML = metrics.map(item => `
    <div class="quality-item">
      <div class="quality-label">${item.label}</div>
      <div class="quality-value">${item.value}</div>
    </div>
  `).join('');
}

/* =============================================
   PAGE: AI INSIGHTS
   ============================================= */
async function renderInsights() {
  const grid = document.getElementById('insights-grid');
  const emptyState = document.getElementById('insights-empty');

  // Use real insights from last forecast, or mock as fallback
  const insights = AppState.lastInsights || (AppState.activeJobId ? MockData.getInsights() : null);

  if (!insights) {
    if (emptyState) emptyState.style.display = 'block';
    if (grid) grid.innerHTML = '';
    return;
  }

  if (emptyState) emptyState.style.display = 'none';

  // Alert banner
  const alertEl = document.getElementById('insights-alert');
  if (alertEl) {
    if (insights.alert) {
      alertEl.textContent = insights.alert;
      alertEl.classList.remove('hidden');
    } else {
      alertEl.classList.add('hidden');
    }
  }

  setEl('insights-summary-text', insights.summary || 'AI analysis of your forecasting results.');

  if (grid && insights.insights) {
    const iconMap = { inventory: '📦', pricing: '💰', supply_chain: '🔗', marketing: '📣', risk: '⚠️' };
    const priorityColor = { high: 'var(--danger)', medium: 'var(--warning)', low: 'var(--success)' };
    grid.innerHTML = insights.insights.map(ins => `
      <div class="chart-card" style="margin-bottom:12px">
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:12px">
          <span style="font-size:1.5rem">${iconMap[ins.type] || '💡'}</span>
          <div style="flex:1">
            <div style="font-size:0.72rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em">${(ins.type || '').replace(/_/g, ' ')}</div>
            <div style="font-weight:700">${ins.title}</div>
          </div>
          <span class="result-badge" style="background:${priorityColor[ins.priority]||'var(--accent)'};color:#fff">${ins.priority}</span>
        </div>
        <p style="color:var(--text-secondary);font-size:0.88rem;margin-bottom:8px">${ins.description}</p>
        <p style="font-size:0.82rem;color:var(--accent)"><strong>Impact:</strong> ${ins.impact}</p>
      </div>
    `).join('');
  }
}

/* =============================================
   SHARED HELPERS
   ============================================= */
function setEl(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function formatNumber(n) {
  if (n == null) return '—';
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K';
  return Math.round(n).toString();
}

function formatDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });
}

function downloadCSV(csvContent, filename) {
  const blob = new Blob([csvContent], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/* =============================================
   ENTRY POINT
   ============================================= */
document.addEventListener('DOMContentLoaded', () => {
  bootstrapAuth();
});
