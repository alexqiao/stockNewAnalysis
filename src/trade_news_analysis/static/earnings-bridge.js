(() => {
  const labels = {
    revenue: '期间收入贡献', net_profit: '归母净利润贡献', eps: '每股收益贡献',
    incremental_revenue: '新增收入', incremental_net_profit: '新增归母净利润', incremental_eps: '新增 EPS',
  };
  const statuses = {complete: '输入完整的情景', partial: '部分可测算', incomplete: '输入待补充', stale: '依据变化，需复核'};
  function paragraph(parent, text) {
    const node = document.createElement('p');
    node.textContent = text;
    parent.append(node);
  }
  function render(card, result) {
    const output = card.querySelector('[data-earnings-result]');
    output.replaceChildren();
    for (const [key, label] of [['contract_amount', '合同总额'], ['attributable_amount', '归属公司的合同额']]) {
      const range = result.contract_stages?.[key];
      if (range) paragraph(output, `${label} · ${range.join(' 至 ')} ${result.contract_stages.currency}`);
    }
    paragraph(output, `${statuses[result.status] || result.status} · ${result.scenario.financial_period || '财务期间未知'} · ${result.currency || '币种未知'}`);
    Object.entries(labels).forEach(([key, label]) => {
      const range = result.outputs[key];
      paragraph(output, `${label}：${range ? range.map(value => Number(value).toPrecision(6)).join(' 至 ') + ' ' + result.currency + (key.includes('eps') ? '/股' : '') : '未知'}`);
    });
    (result.blockers || []).forEach(item => paragraph(output, item));
    if (result.assumptions.length) paragraph(output, '含人工假设：' + result.assumptions.join('、'));
    const history = card.querySelector('[data-earnings-history]');
    history.replaceChildren();
    (result.history || []).forEach(item => {
      const detail = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = `#${item.revision} · ${item.recorded_at}`;
      const pre = document.createElement('pre');
      pre.style.whiteSpace = 'pre-wrap';
      pre.style.overflowWrap = 'anywhere';
      pre.textContent = JSON.stringify(item, null, 2);
      detail.append(summary, pre);
      history.append(detail);
    });
  }
  document.querySelectorAll('[data-earnings-form]').forEach(form => {
    form.addEventListener('submit', async event => {
      event.preventDefault();
      if (form.dataset.busy === 'true') return;
      const data = new FormData(form);
      const scenario = {};
      for (const key of ['financial_period', 'period_start', 'period_end', 'period_note', 'contract_currency', 'reporting_currency']) {
        scenario[key] = data.get(key) || (key.startsWith('period_') && key !== 'period_note' ? null : '');
      }
      form.querySelectorAll('[data-earnings-input]').forEach(group => {
        const key = group.dataset.earningsInput;
        scenario[key] = {};
        for (const field of ['basis', 'low', 'high', 'source_url', 'source_quote', 'note']) {
          const value = data.get(`${key}.${field}`);
          scenario[key][field] = ['low', 'high'].includes(field) ? (value === '' ? null : Number(value)) : value;
        }
      });
      const payload = {
        scenario, expected_revision: Number(data.get('expected_revision')),
        expected_evidence_version: Number(data.get('expected_evidence_version')),
        expected_input_fingerprint: data.get('expected_input_fingerprint'),
      };
      const status = form.querySelector('[role="status"]');
      const button = form.querySelector('button');
      form.dataset.busy = 'true';
      form.setAttribute('inert', '');
      button.disabled = true;
      status.textContent = '正在保存…';
      try {
        const response = await fetch(form.dataset.endpoint, {
          method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
        });
        const body = await response.json().catch(() => ({}));
        if (!response.ok) {
          const detail = typeof body.detail === 'string' ? body.detail : Array.isArray(body.detail)
            ? body.detail.map(item => `${item.loc.slice(1).join('.')}: ${item.msg}`).join('；') : `HTTP ${response.status}`;
          throw new Error(detail);
        }
        form.elements.expected_revision.value = body.revision;
        form.elements.expected_evidence_version.value = body.evidence_version;
        form.elements.expected_input_fingerprint.value = body.input_fingerprint;
        render(form.closest('[data-earnings-card]'), body);
        status.textContent = body.message;
      } catch (error) {
        status.textContent = `${error.message}；当前草稿已保留。若提交结果未知，请重新打开事件页核对历史后再提交。`;
      } finally {
        form.dataset.busy = 'false';
        form.removeAttribute('inert');
        button.disabled = false;
      }
    });
  });
})();
