'use strict';

function researchMessage(element, message) {
  if (!element) return;
  element.textContent = message;
  element.classList.remove('hidden');
}
const changedFields = new WeakMap();
const sectionRevisions = new Map();
function researchRequest(url, method, payload) {
  return window.RunPoller.request(url, {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
}
async function refreshResearchSection(form, result) {
  let section = form.closest('section');
  if (!section?.id || (!section.dataset.summaryUrl && !result.section_html)) return;
  const id = section.id;
  const revision = (sectionRevisions.get(id) || 0) + 1;
  sectionRevisions.set(id, revision);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 20000);
  try {
    let html = result.section_html;
    if (!html) {
      const response = await fetch(section.dataset.summaryUrl, {signal: controller.signal});
      if (!response.ok) throw new Error('资料已保存，暂时无法更新页面摘要。');
      html = await response.text();
    }
    if (sectionRevisions.get(id) !== revision) return;
    section = document.getElementById(id);
    const updated = new DOMParser().parseFromString(html, 'text/html').getElementById(id);
    if (!section || !updated) return;
    // Retain every editor in this section, including unrelated unsaved drafts.
    section.querySelectorAll('form').forEach(existing => {
      const replacement = [...updated.querySelectorAll('form')].find(item => item.dataset.endpoint === existing.dataset.endpoint);
      if (replacement) {
        const details = existing.closest('details');
        if (details && section.contains(details) && replacement.closest('details')) {
          replacement.closest('details').open = details.open;
        }
        if (existing === form && form.dataset.riskDefaults) {
          replacement.querySelectorAll('[name]').forEach(input => {
            const field = existing.elements.namedItem(input.name);
            if (field) field.value = input.value;
          });
          replacement.querySelectorAll('[data-source]').forEach(note => {
            const old = existing.querySelector('#' + note.id); if (old) old.replaceWith(note);
          });
        }
        replacement.replaceWith(existing);
      } else if (existing === form || existing.dataset.dirty === 'true') {
        // A confirmed event can leave the queue before its new analysis finishes.
        // Keep its editor connected so the save result and other drafts stay visible.
        updated.appendChild(existing.closest('[data-fact-review]') || existing);
      }
    });
    section.replaceWith(updated);
  } finally { window.clearTimeout(timer); }
}
document.addEventListener('input', event => {
  const form = event.target.closest('.research-form');
  if (!form || !event.target.name) return;
  const changed = changedFields.get(form) || new Set();
  changed.add(event.target.name); changedFields.set(form, changed); form.dataset.dirty = 'true';
});
document.addEventListener('change', event => {
  if (event.target.matches('[data-proof-status]')) {
    for (const name of ['source_url', 'source_quote']) {
      event.target.form.elements.namedItem(name).required = event.target.value !== 'pending';
    }
  }
  if (event.target.matches('[data-timing-candidate]')) {
    const form = event.target.form;
    const candidate = JSON.parse(event.target.selectedOptions[0]?.dataset.proposal || '{}');
    for (const key of ['first_disclosed_at', 'financial_period', 'source_url', 'document_id', 'source_quote']) {
      form.elements.namedItem(key).value = candidate[key] || '';
    }
    form.querySelector('[data-original-fact-confirmed]').checked = false;
    form.dataset.dirty = 'true';
  }
  if (event.target.matches('[data-related-report]')) {
    event.target.form.elements.namedItem('event_id').value = event.target.selectedOptions[0]?.dataset.eventId || '';
  }
});
document.addEventListener('submit', async event => {
  const form = event.target;
  if (!form.matches('.research-form')) return;
  event.preventDefault();
  if (form.dataset.saving === 'true' || !form.reportValidity()) return;
  const message = form.querySelector('[role="status"]');
  const payload = {};
  if (form.hasAttribute('data-revision')) payload.expected_revision = Number(form.dataset.revision);
  form.querySelectorAll('[name]:not(:disabled)').forEach(input => {
    if (form.dataset.riskDefaults && !(changedFields.get(form) || new Set()).has(input.name)) return;
    const value = input.value.trim();
    if (input.dataset.reportField) {
      if (value) (payload.financial_report ??= {})[input.dataset.reportField] = input.type === 'number' ? Number(value) : value;
      return;
    }
    payload[input.name] = input.type === 'checkbox' ? input.checked : value === '' ? null :
      (input.type === 'number' || ['article_id', 'event_id', 'expected_evidence_version', 'expected_revision'].includes(input.name) ? Number(value) : value);
  });
  const controls = [...form.querySelectorAll('button')].map(button => [button, button.disabled]);
  form.dataset.saving = 'true'; form.inert = true;
  controls.forEach(([button]) => { button.disabled = true; });
  researchMessage(message, '正在保存…');
  try {
    const result = await researchRequest(form.dataset.endpoint, form.dataset.method || 'POST', payload);
    if (form.hasAttribute('data-revision')) form.dataset.revision = result.revision;
    if (form.hasAttribute('data-proof-review') && Number.isInteger(result.revision)) {
      form.closest('[data-proof-panel]').querySelectorAll('[data-proof-review]').forEach(editor => {
        // Our own save changes the shared review revision, while preserving sibling drafts.
        editor.elements.namedItem('expected_revision').value = result.revision;
      });
    }
    if (form.hasAttribute('data-fact-timing') && Number.isInteger(result.evidence_version)) {
      form.elements.namedItem('expected_evidence_version').value = result.evidence_version;
      const status = form.closest('[data-fact-review]')?.querySelector('[data-fact-status]');
      if (status && result.fact_time_verified) status.textContent = '首次披露已核验；重评状态见下方';
    }
    changedFields.delete(form); delete form.dataset.dirty;
    researchMessage(message, '已保存，正在更新本节摘要…');
    try { await refreshResearchSection(form, result); researchMessage(message, result.reanalysis?.message || result.message || '已保存并更新本节资料；其他表单的草稿保留。'); }
    catch (_) { researchMessage(message, '已保存。页面摘要暂未更新，可稍后重新查看；其他草稿保留。'); }
  } catch (error) {
    if (form.hasAttribute('data-revision') && window.RunPoller.showRevisionConflict(message, error,
      revision => { form.dataset.revision = revision; })) return;
    researchMessage(message, error.status === 409 ?
      `${error.message}。当前草稿已保留，请重新打开事件核对最新依据后再提交。` : error.message);
  }
  finally {
    form.inert = false; delete form.dataset.saving;
    controls.forEach(([button, disabled]) => { button.disabled = disabled; });
  }
});
document.addEventListener('click', async event => {
  const button = event.target.closest?.('[data-verification-refresh]');
  if (!button || button.disabled) return;
  const section = button.closest('section');
  const message = section.querySelector('[data-verification-message]');
  button.disabled = true;
  researchMessage(message, '正在检查已有核验依据…');
  try {
    const payload = button.dataset.securityId ? {security_ids: [Number(button.dataset.securityId)]} : {};
    const result = await researchRequest('/api/v1/research/verification/refresh', 'POST', payload);
    researchMessage(message, `已自动核验 ${result.verified_event_ids.length} 项。${result.reanalysis?.message || ''} 重新查看可更新列表，当前草稿保留。`);
  } catch (error) { researchMessage(message, error.message); }
  finally { button.disabled = false; }
});
const recordsState = new WeakMap();
function recordTime(value) {
  if (!value) return '未知';
  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) return value;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) :
    date.toLocaleString('zh-CN', {hour12: false, timeZoneName: 'short'});
}
function renderResearchRecord(kind, record) {
  const card = document.createElement('article'); card.className = 'social-context-post';
  const add = (tag, text) => {
    const element = document.createElement(tag); element.textContent = text; card.appendChild(element);
  };
  if (kind === 'financial_facts') {
    add('h3', record.concept || '财务事实');
    add('p', `${record.value ?? '未知'} ${record.unit || ''} · ${record.period_start || '未知'} 至 ${record.period_end || '未知'}`);
    add('p', `${record.form || ''} ${record.accession || ''} · 财务期间：${record.fiscal_period || '未知'}`);
  } else if (kind === 'disclosures') {
    add('h3', record.title || '原始披露');
    add('p', record.excerpt || '已保存出处，正文仍需打开原始文件核对。');
    add('p', `内容状态：${record.content_status || '未知'} · 发布：${recordTime(record.published_at)}`);
  } else if (kind === 'expectations') {
    add('h3', `${record.metric || '预期'} · ${record.financial_period || '期间未知'}`);
    if (record.missing_fields?.length) add('p', '预期存在但缺单位口径 · ' + record.missing_fields.join('、'));
    add('p', `${record.value ?? '未知'} ${record.unit || ''} · ${record.is_pre_release ? '发布前已记录' : '后获知 / 不用于发布前比较'}`);
    add('p', `关联事件：${record.event_key || '未知'} · 出处声明时间：${recordTime(record.expected_at)}`);
  } else {
    const statuses = {scheduled: '已安排', confirmed: '已确认', estimated: '预计', provider_reported: '提供方披露', reported: '已公布', released: '已公布', completed: '已完成', cancelled: '已取消'};
    const precision = {date: '仅日期', datetime: '精确时间', bmo: '盘前', amc: '盘后', dmh: '盘中'};
    add('h3', `${record.title || '事件安排'} · 第 ${record.revision} 版`);
    add('p', `${recordTime(record.scheduled_at || record.scheduled_date)} · 事件时区：${record.timezone || '未知'} · ${precision[record.time_precision] || record.time_precision || '精度未知'}`);
    add('p', `${statuses[record.status] || record.status || '未知'} · 事件标识：${record.event_key || '未知'}`);
  }
  add('small', `来源：${record.source || '未知'} · 可知时间：${recordTime(record.available_at)} · 核对时间：${recordTime(record.observed_at)}`);
  try {
    const url = new URL(record.source_url);
    if (['http:', 'https:'].includes(url.protocol)) {
      const link = document.createElement('a'); link.textContent = '查看原始出处 ↗';
      link.href = url.href; link.target = '_blank'; link.rel = 'noopener noreferrer'; card.appendChild(link);
    }
  } catch (_) { /* A missing source remains visible as a record without a link. */ }
  return card;
}
function extendCalendarChoices(details, records) {
  const workbench = details.closest('.research-workbench');
  records.filter(record => record.security_id === Number(details.dataset.recordsSecurityId)).forEach(record => {
    workbench.querySelectorAll('select[name="event_key"], #company-calendar-keys').forEach(choices => {
      if ([...choices.querySelectorAll('option')].some(option => option.value === record.event_key)) return;
      const selected = choices.value;
      const option = document.createElement('option'); option.value = record.event_key;
      option.textContent = `${record.title} · ${record.scheduled_date}`; choices.appendChild(option);
      if (choices instanceof HTMLSelectElement) choices.value = selected;
    });
  });
}
async function loadResearchRecords(details) {
  const state = recordsState.get(details) || {loading: false, loaded: false, cursor: null, count: 0};
  recordsState.set(details, state);
  if (state.loading || (state.loaded && !state.cursor)) return;
  const button = details.querySelector('[data-records-more]');
  const status = details.querySelector('[data-records-status]');
  state.loading = true; button.disabled = true; status.textContent = '正在读取资料…';
  const query = new URLSearchParams({kind: details.dataset.researchRecords, limit: '20', as_of: details.dataset.recordsAsOf});
  if (state.cursor) query.set('before_id', state.cursor);
  try {
    const result = await window.RunPoller.request(details.dataset.recordsEndpoint + '?' + query.toString());
    if (!details.isConnected) return;
    const fragment = document.createDocumentFragment();
    result.items.forEach(record => fragment.appendChild(renderResearchRecord(details.dataset.researchRecords, record)));
    details.querySelector('[data-records-list]').appendChild(fragment);
    if (details.dataset.researchRecords === 'calendar') extendCalendarChoices(details, result.items);
    state.loaded = true; state.cursor = result.next_cursor; state.count += result.items.length;
    details.querySelector('[data-records-count]').textContent = `已读取 ${state.count} / ${result.total} 条`;
    button.hidden = !state.cursor; button.textContent = '读取更多';
    status.textContent = state.cursor ? '本页已读取，可继续读取更早的记录。' :
      (state.count ? '已读取全部记录。' : '暂无保存的记录。');
  } catch (error) {
    if (!details.isConnected) return;
    status.textContent = `读取失败：${error.message}。已读取的记录保留，可重试。`;
    button.hidden = false; button.textContent = '重试读取';
  } finally { state.loading = false; button.disabled = false; }
}
document.addEventListener('toggle', event => {
  const details = event.target;
  if (details.matches?.('[data-research-records]') && details.open && !recordsState.get(details)?.loaded) {
    loadResearchRecords(details);
  }
}, true);
document.addEventListener('click', event => {
  const button = event.target.closest?.('[data-records-more]');
  if (button && !button.disabled) loadResearchRecords(button.closest('[data-research-records]'));
});
const refreshButton = document.getElementById('refresh-research');
if (refreshButton) {
  const storageKey = 'research-active-run';
  const message = document.getElementById('research-message');
  let monitorHandle;
  function monitor(runId) {
    monitorHandle?.stop();
    refreshButton.disabled = true;
    monitorHandle = window.RunPoller.start({runId, storageKey,
      onUpdate: run => researchMessage(message, `研究任务 #${runId}：${run.phase || run.status}，可继续编辑资料。`),
      onComplete: run => {
        refreshButton.disabled = false;
        researchMessage(message, ['complete', 'completed'].includes(run.status) ?
          '研究刷新完成。重新查看页面可更新结果，当前草稿保留。' :
          `研究任务${run.status === 'partial' ? '部分完成' : '失败'}：${(run.errors || []).join('；') || '请到运行状态页查看来源结果。'}`);
      },
      onError: error => { refreshButton.disabled = false; researchMessage(message, error.message); }
    });
  }
  refreshButton.addEventListener('click', async () => {
    if (refreshButton.disabled) return;
    const previous = window.RunPoller.restore(storageKey);
    if (previous) { monitor(previous); return; }
    refreshButton.disabled = true;
    try { const result = await researchRequest('/api/v1/research/refresh', 'POST', {}); monitor(result.run_id); }
    catch (error) { refreshButton.disabled = false; researchMessage(message, error.message); }
  });
  const runId = window.RunPoller.restore(storageKey);
  if (runId) monitor(runId);
  window.addEventListener('pageshow', event => {
    if (event.persisted) { const pending = window.RunPoller.restore(storageKey); if (pending) monitor(pending); }
  });
}

function renderCalibration(data) {
  const root = document.getElementById('calibration-content');
  const labels = {
    action_counterfactual: '动作与维持持仓的情景对照', scope_note: '适用范围',
    scoring_rule_version: '评分规则', by_scoring_rule_version: '按评分规则分组',
    complete_count: '已完成情景', unavailable_count: '不能计算的情景',
    legacy_unavailable_count: '历史未冻结动作输入', unavailable_by_reason: '不能计算的原因',
    scenario_type: '情景类型', currency: '计价币种', adjustment_sample_count: '仓位调整独立样本',
    unchanged_sample_count: '等待或持有独立样本',
    mean_incremental_pnl_amount: '平均增量盈亏金额（不含等待样本）',
    mean_incremental_portfolio_return_pct: '平均组合增量贡献 %',
    portfolio_return_sample_count: '组合净值可比样本', samples: '独立样本明细',
    recorded_quantity: '冻结持仓股数', proposed_delta_quantity: '情景调整股数（非成交）',
    ending_quantity: '情景调整后股数', quantity_basis: '数量依据',
    entry_raw_price: '实际入场日未复权价格', exit_raw_price: '期末未复权价格',
    trade_cost_amount: '初次调整费用及滑点', baseline_pnl_amount: '维持持仓的盈亏',
    scenario_pnl_amount: '情景持仓的盈亏', incremental_pnl_amount: '相对维持持仓的增量盈亏',
    incremental_portfolio_return_pct: '相对组合净值的增量贡献 %',
    worst_incremental_close_pnl_amount: '窗口内最差收盘增量盈亏金额',
    comparison: '相对基线', notes: '口径说明', entry_date: '入场日', exit_date: '期末日',
    source_version: '行情来源版本', code: '原因代码',
    policy_version: '规则版本', evidence_rule_version: '证据规则', freshness_rule_version: '新鲜度规则', by_freshness_rule_version: '按新鲜度规则分组', recording_version: '行动记录口径', evaluation_version: '评估口径',
    market: '市场', horizon: '周期', action_code: '行动',
    sample_size: '成熟样本', count: '样本数', execution_ready: '执行条件齐备',
    hit_rate: '方向命中率', mean_net_return_pct: '平均扣成本收益 %',
    mean_return_pct: '平均绝对收益 %', mean_excess_return_pct: '平均超额收益 %',
    mean_drawdown_pct: '平均最大回撤 %', status: '验证状态', evidence: '证据程度',
    observed_win_rate: '观察命中率', confidence_bucket: '模型置信度区间',
    mean_confidence: '平均模型置信度', pending_count: '待验证',
    sufficient: '样本是否充足', min_samples: '最低样本要求', minimum_samples: '最低样本要求', note: '说明',
    total_snapshot_count: '已记录快照', completed_count: '成熟结果', calibration_status: '验证状态',
    direction: '事件方向', record_count: '记录数量', independent_sample_count: '独立证券窗口样本', duplicates_excluded: '排除重复记录',
    minimum_trade_dates: '最低不同入场日期数', distinct_entry_date_count: '不同入场日期数',
    independent_window_count: '独立证券交易窗口', missing_window_count: '缺失或无效实际窗口',
    sample_unit_version: '样本口径', cost_known_trade_date_count: '成本可比交易日期数',
    industry_trade_date_count: '行业可比交易日期数', adjustment_trade_date_count: '仓位调整交易日期数',
    portfolio_return_trade_date_count: '组合收益可比交易日期数',
    direction_accuracy: '事件方向命中率', direction_accuracy_interval_95: '方向命中率 95% 区间',
    cost_known_sample_count: '成本已知样本', mean_directional_benefit_pct: '平均方向收益（含成本，%）',
    absolute_return_percentiles: '绝对收益分位数（%）', worst_close_drawdown_pct: '最差收盘回撤（%）',
    reliability: '置信度分组诊断', calibrated_probability: '校准后概率', confidence_range: '模型置信度区间',
    sample_count: '样本数', empirical_direction_accuracy: '实际方向命中率', interval_95: '95% 区间',
    industry_excess_return_percentiles: '行业超额收益分布（%）', industry_sample_count: '行业可比样本',
    pending_by_reason: '待验证原因', pending_samples: '待验证样本', pending_sample_limit: '最多展示条数',
    snapshot_id: '行动记录', security_id: '证券', recorded_at: '记录时间', reason: '原因',
    due_at: '预计成熟时间', window_start: '窗口起点', window_end: '窗口终点',
    missing_dates: '缺失交易日', missing_fields: '缺失字段', attempts: '尝试次数',
    last_attempt_at: '最近尝试', next_attempt_at: '下次尝试', label: '状态',
    '0.1': '10% 分位', '0.5': '中位数', '0.9': '90% 分位'
  };
  const scenarioLabels = {
    risk_capacity_buy: '风险上限买入情景', risk_capacity_reduce: '风险约束减仓情景',
    unchanged_position: '维持原仓位', improved: '情景优于维持持仓', worse: '情景差于维持持仓',
    equal: '相同', unchanged: '无调整，与基线相同', complete: '已完成', unavailable: '不可计算',
    'risk-capacity-scenarios-v1': '风险容量情景 v1',
    'fixed-window-position-difference-v1': '固定窗口持仓差分 v1',
    'evidence-core-max-v3': '核心证据评分 v3',
  };
  const format = value => value === null || value === undefined ? '未知' :
    typeof value === 'string' && scenarioLabels[value] ? scenarioLabels[value] :
    typeof value === 'boolean' ? (value ? '是' : '否') :
    typeof value === 'number' ? (Number.isInteger(value) ? String(value) : value.toFixed(3)) :
    ({descriptive_only:'仅描述观察',insufficient_samples:'样本不足',bullish:'偏多',bearish:'偏空',neutral:'无方向',unassessed:'尚未评估',queued:'待验证',not_mature:'等待成熟',source_failed:'来源失败',history_missing:'历史行情缺失',adjustment_unverified:'复权未核验',currency_mismatch:'币种不一致',volume_unknown:'成交量未知',price_invalid:'价格无效',calendar_unavailable:'交易日历不可用',suspension_limit:'停牌超出本批检查范围','original-sources-v2':'原始出处去重 v2','execution-actions-v2':'执行动作 v2','legacy-v1':'历史记录 v1','exchange-close-sessions-v1':'交易所收盘时效 v1','weekday-sessions-v1':'历史工作日时效 v1','dated-history-v1':'实际历史窗口 v1','dated-history-v2':'实际历史窗口 v2','strict-sessions-v3':'完整交易日验证 v3'}[value] || String(value));
  function renderObject(obj, parent) {
    Object.entries(obj).forEach(([key, value]) => {
      if (Array.isArray(value)) {
        const heading = document.createElement('h3'); heading.textContent = key === 'groups' ? '按市场、周期、规则与记录口径分组' : key === 'calibration' ? '置信度与实际结果' : (labels[key] || key); parent.appendChild(heading);
        if (!value.length) { const p = document.createElement('p'); p.textContent = '暂无成熟样本'; parent.appendChild(p); }
        value.forEach(item => {
          const card = document.createElement('article'); card.className = 'social-context-post';
          typeof item === 'object' && item !== null ? renderObject(item, card) : card.appendChild(document.createTextNode(format(item)));
          if (key === 'pending_samples' && item.snapshot_id) {
            const button = document.createElement('button'); button.className = 'secondary'; button.textContent = '重试验证';
            const status = document.createElement('p'); status.setAttribute('role', 'status');
            button.addEventListener('click', async () => {
              if (button.disabled) return; button.disabled = true;
              try { const result = await researchRequest(`/api/v1/research/validation/${item.snapshot_id}/retry`, 'POST', {}); status.textContent = result.message || '已加入验证队列。'; }
              catch (error) { status.textContent = error.message; button.disabled = false; }
            });
            card.append(button, status);
          }
          parent.appendChild(card);
        });
      } else if (value && typeof value === 'object') {
        const details = document.createElement('details'); const title = document.createElement('summary'); title.textContent = labels[key] || key; details.appendChild(title); renderObject(value, details); parent.appendChild(details);
      } else { const span = document.createElement('span'); span.className = 'calibration-stat'; span.textContent = (labels[key] || key) + '：' + format(value); parent.appendChild(span); }
    });
  }
  renderObject(data, root);
}

const calibrationButton = document.getElementById('load-calibration');
calibrationButton?.addEventListener('click', async () => {
  if (calibrationButton.disabled) return;
  calibrationButton.disabled = true;
  const status = document.getElementById('calibration-status');
  status.textContent = '正在读取历史校准统计…';
  try {
    renderCalibration(await window.RunPoller.request(calibrationButton.dataset.endpoint));
    calibrationButton.hidden = true;
    status.textContent = '历史校准统计已加载。';
  } catch (error) {
    status.textContent = error.message;
    calibrationButton.disabled = false;
  }
});
