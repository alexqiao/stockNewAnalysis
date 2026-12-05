(() => {
  'use strict';
  const metricLabels = {revenue: '收入', net_income: '净利润', operating_cash_flow: '经营现金流', diluted_shares: '稀释加权平均股数'};
  const statusLabels = {met: '符合已设条件', breached: '触及复核条件', unknown: '证据不足'};
  const number = value => value == null ? '未知' : Number(value).toLocaleString('zh-CN', {maximumFractionDigits: 2});
  function node(tag, text) { const element = document.createElement(tag); if (text != null) element.textContent = text; return element; }
  function comparison(value) {
    if (!value || value.status !== 'available') return value?.note || '缺少可比期间';
    const change = value.change_pct == null ? `变化 ${number(value.change)}（基期非正，不算增长率）` : `${value.change_pct >= 0 ? '+' : ''}${number(value.change_pct)}%`;
    return `${change} · 基数 ${number(value.baseline.value)} ${value.baseline.unit}${value.warning ? ' · ' + value.warning : ''}`;
  }
  function list(target, values) { target.replaceChildren(...values.map(value => node('li', value))); }
  function profileText(profile) {
    const methods = {unset: '尚未选择', pe: '盈利与 PE 情景', dcf: '现金流情景', ev_sales: '收入与企业价值情景', nav: '净资产 / 基金持仓', other: '其他方法'};
    const lines = [`持有理由：${profile.holding_reason || '未填写'}`, `持有期限：${profile.investment_horizon || '未填写'}`, `关键假设：${profile.key_assumptions.join('；') || '未填写'}`, `反证：${profile.falsifiers.join('；') || '未填写'}`, `资产类型：${{auto: '使用已有资产资料', company: '经营公司', fund: '基金 / ETF'}[profile.asset_kind]}`, `估值方法：${methods[profile.valuation_method]}`, `估值假设：${profile.valuation_assumptions || '未填写'}`];
    for (const check of profile.checkpoints) lines.push(`复核条件：${metricLabels[check.metric]} · ${check.period === 'quarter' ? '季度' : '年度'} · ${check.measure === 'yoy_pct' ? '同比' : '披露数值'} ${check.operator === 'gte' ? '至少' : '不高于'} ${check.threshold} ${check.measure === 'yoy_pct' ? '%' : check.unit} · ${check.rationale || '未填写理由'}`);
    return lines.join('\n');
  }
  function render(panel, data) {
    panel.querySelector('[data-company-label]').textContent = data.fundamentals.label;
    panel.querySelector('[data-company-summary-text]').textContent = data.fundamentals.summary;
    panel.querySelector('[data-company-scope]').textContent = data.fundamentals.scope_note || '';
    panel.querySelector('[data-company-thesis]').textContent = data.thesis.note;
    panel.querySelector('[data-company-valuation]').textContent = data.valuation.note;
    panel.querySelector('[data-company-valuation-assumptions]').textContent = data.valuation.assumptions || '';
    const price = data.valuation.pe?.comparison_price;
    panel.querySelector('[data-company-comparison-price]').textContent = price?.value != null ? `估值比较价 ${number(price.value)} · ${price.source || '来源未知'} · ${price.as_of || '日期未知'}` : '';
    list(panel.querySelector('[data-company-changes]'), data.changes.items);
    list(panel.querySelector('[data-company-gaps]'), data.fundamentals.gaps);
    list(panel.querySelector('[data-company-questions]'), data.fundamentals.review_questions);
    const rows = [];
    for (const metric of data.fundamentals.metrics) {
      for (const [kind, label] of [['quarter', '季度'], ['half_year', '半年度'], ['nine_month', '九个月累计'], ['annual', '年度'], ['instant', '期末']]) {
        const period = metric[kind], point = period?.latest;
        if (!point) continue;
        const row = node('tr');
        const scope = ['单季', '累计'].includes(point.fiscal_period) ? `（${point.fiscal_period}）` : '';
        [metric.label + ' · ' + label + scope, `${point.period_start || '时点'} 至 ${point.period_end}`, `${number(point.value)} ${point.unit}`, comparison(period.yoy), comparison(period.previous)].forEach(value => row.append(node('td', value)));
        const source = node('td');
        try {
          const url = new URL(point.source_url);
          if (!['http:', 'https:'].includes(url.protocol)) throw new Error('invalid source');
          const link = node('a', point.source + ' ↗'); link.href = url.href; link.target = '_blank'; link.rel = 'noopener noreferrer'; source.append(link);
        } catch (_) { source.textContent = point.source || '来源未知'; }
        source.append(node('br'), node('small', '可知于 ' + point.available_at)); row.append(source); rows.push(row);
      }
    }
    if (!rows.length) { const row = node('tr'), cell = node('td', '暂无可比较的公司财务期间。'); cell.colSpan = 6; row.append(cell); rows.push(row); }
    panel.querySelector('[data-company-metrics] tbody').replaceChildren(...rows);
    panel.querySelector('[data-company-checks]').replaceChildren(...data.thesis.checkpoints.map(check => node('p', `${statusLabels[check.status]} · ${check.rationale || metricLabels[check.metric]} · 实际值 ${number(check.actual)} ${check.actual_unit || ''} · ${check.period_end || '期间未知'} · ${check.note}`)));
    const history = panel.querySelector('[data-company-history]');
    history.replaceChildren(...data.history.map(item => node('p', `观察 #${item.id} · ${item.recorded_at} · ${item.summary || ''} ${(item.changes || []).join('；')}`)));
    for (const revision of data.profile.history) {
      const detail = node('details'); detail.append(node('summary', `档案版本 ${revision.revision} · ${revision.recorded_at}`), node('pre', profileText(revision.payload))); history.append(detail);
    }
  }
  function checkpoint(editor, initial = {}) {
    const row = node('div'); row.className = 'company-checkpoint'; row.dataset.companyCheckpoint = '';
    const choices = {metric: metricLabels, period: {quarter: '季度', annual: '年度'}, measure: {yoy_pct: '同比百分数', value: '披露数值'}, operator: {gte: '至少达到', lte: '不高于'}};
    const labels = {metric: '指标', period: '期间', measure: '比较方式', operator: '条件', threshold: '阈值', unit: '披露数值单位', rationale: '为何影响持仓理由'};
    for (const [key, label] of Object.entries(labels)) {
      const wrapper = node('label', label), input = node(choices[key] ? 'select' : 'input');
      input.dataset.checkField = key;
      if (choices[key]) Object.entries(choices[key]).forEach(([value, title]) => { const option = node('option', title); option.value = value; input.append(option); });
      else if (key === 'threshold') { input.type = 'number'; input.step = 'any'; input.required = true; }
      else { input.type = 'text'; input.maxLength = key === 'unit' ? 40 : 1000; }
      if (initial[key] != null) input.value = initial[key];
      wrapper.append(input); row.append(wrapper);
    }
    const remove = node('button', '删除条件'); remove.type = 'button'; remove.className = 'secondary'; remove.addEventListener('click', () => row.remove()); row.append(remove); editor.append(row);
  }
  document.querySelectorAll('[data-company-panel]').forEach(panel => {
    const initial = JSON.parse(panel.querySelector('[data-company-initial]').textContent);
    const form = panel.querySelector('[data-company-form]'), status = panel.querySelector('[data-company-status]');
    const endpoint = panel.dataset.endpoint;
    let needsCheck = false, remote = null;
    const editor = panel.querySelector('[data-company-checkpoint-editor]');
    if (editor) initial.profile.payload.checkpoints.forEach(item => checkpoint(editor, item));
    function busy(value) {
      panel.dataset.busy = String(value);
      if (form) form.toggleAttribute('inert', value);
      const capture = panel.querySelector('[data-company-capture]'); if (capture) capture.disabled = value;
    }
    async function perform(operation) {
      if (panel.dataset.busy === 'true') return;
      busy(true); status.textContent = '正在处理…';
      try { await operation(); }
      catch (error) { status.textContent = `${error.message}；当前草稿已保留。`; }
      finally { busy(false); }
    }
    panel.querySelector('[data-company-add-check]')?.addEventListener('click', () => {
      if (editor.children.length >= 20) { status.textContent = '最多保存 20 项量化条件。'; return; }
      checkpoint(editor);
    });
    panel.querySelector('[data-company-capture]')?.addEventListener('click', () => perform(async () => {
      const data = await RunPoller.request(endpoint + '/observations', {method: 'POST'});
      render(panel, data); status.textContent = data.message;
    }));
    if (!form) return;
    form.addEventListener('submit', event => {
      event.preventDefault();
      if (needsCheck) { status.textContent = '上次保存结果需要核对。请先核对服务器版本，确认后再保存当前草稿。'; return; }
      if (!form.reportValidity()) return;
      const values = new FormData(form), profile = {};
      for (const key of ['holding_reason', 'investment_horizon', 'valuation_method', 'valuation_assumptions', 'asset_kind']) profile[key] = String(values.get(key) || '').trim();
      for (const key of ['key_assumptions', 'falsifiers']) profile[key] = String(values.get(key) || '').split('\n').map(value => value.trim()).filter(Boolean);
      profile.checkpoints = [...editor.children].map(row => Object.fromEntries([...row.querySelectorAll('[data-check-field]')].map(input => [input.dataset.checkField, input.dataset.checkField === 'threshold' ? Number(input.value) : input.value.trim()])));
      const body = JSON.stringify({expected_revision: Number(values.get('expected_revision')), profile});
      perform(async () => {
        try {
          const data = await RunPoller.request(endpoint, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body});
          form.elements.expected_revision.value = data.profile.revision;
          render(panel, data); status.textContent = data.message;
          remote = null; panel.querySelector('[data-company-accept-revision]').hidden = true;
        } catch (error) {
          needsCheck = error.status !== 422;
          throw error;
        }
      });
    });
    panel.querySelector('[data-company-check-latest]').addEventListener('click', () => perform(async () => {
      const data = await RunPoller.request(endpoint);
      remote = data.profile;
      const output = panel.querySelector('[data-company-remote-profile]'); output.hidden = false;
      output.textContent = `服务器档案版本 ${remote.revision}\n${profileText(remote.payload)}`;
      panel.querySelector('[data-company-accept-revision]').hidden = false;
      status.textContent = '已读取服务器版本；编辑区仍保留当前草稿。核对后再确认版本。';
    }));
    panel.querySelector('[data-company-accept-revision]').addEventListener('click', () => {
      if (!remote) return;
      form.elements.expected_revision.value = remote.revision; needsCheck = false;
      panel.querySelector('[data-company-accept-revision]').hidden = true;
      status.textContent = '已确认版本。当前草稿尚未提交，可继续编辑后保存。';
    });
  });
})();
