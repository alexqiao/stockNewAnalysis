'use strict';

(() => {
  const root = document.getElementById('analysis-recovery');
  if (!root) return;
  const endpoint = '/api/v1/analysis-recovery';
  const preview = document.getElementById('recovery-preview');
  const quick = document.getElementById('recovery-pending');
  const submit = document.getElementById('recovery-submit');
  const limit = document.getElementById('recovery-limit');
  const mode = document.getElementById('recovery-mode');
  const message = document.getElementById('recovery-message');
  const candidates = document.getElementById('recovery-candidates');
  const batches = document.getElementById('recovery-batches');
  const refresh = document.getElementById('recovery-refresh');
  const storageKey = 'analysis-recovery-pending-request';
  const labels = {queued: '排队中', pending_model: '等待模型配置', running: '运行中', completed: '完成', failed: '失败', skipped: '跳过', interrupted: '任务中断'};
  const modeLabels = {recent_pending: '近7天待分析事件', recent_stale: '近7天过期分析', failed: '近7天失败分析'};
  const skipLabels = {not_pending: '事件已进入其他分析状态', outside_recent_window: '报道已超过7天，不再重评', missing_news_time: '报道发布时间未知', future_news_time: '报道发布时间在未来', no_eligible_source: '无可用原文来源', not_stale: '当前分析已不再过期', not_failed: '当前分析已不再失败', no_active_watchlist_link: '已无当前自选股关联', evidence_version_changed: '证据版本已变化，请重新预览'};
  let pendingRequest = null;
  let previewLimit = 20;
  let previewMode = 'recent_stale';
  let timer;
  let stopped = false;
  let loading = false;
  const say = text => { message.textContent = text; };
  const node = (tag, text) => { const element = document.createElement(tag); element.textContent = text; return element; };
  const post = (path, payload) => window.RunPoller.request(endpoint + path, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
  const requestKey = () => [...crypto.getRandomValues(new Uint8Array(16))]
    .map(value => value.toString(16).padStart(2, '0')).join('');
  function storePending(value) {
    pendingRequest = value;
    try { if (value) localStorage.setItem(storageKey, JSON.stringify(value)); else localStorage.removeItem(storageKey); } catch (_) { /* Submission remains idempotent in this tab. */ }
  }
  try { pendingRequest = JSON.parse(localStorage.getItem(storageKey) || 'null'); } catch (_) { pendingRequest = null; }
  if (pendingRequest) {
    submit.disabled = false; submit.textContent = '确认上次提交结果';
    preview.disabled = quick.disabled = true; limit.disabled = true; mode.disabled = true;
    mode.value = pendingRequest.mode || 'failed';
    say('上次提交结果尚未确认。点击确认会使用同一请求编号，不会重复创建批次。');
  }
  const selected = () => [...candidates.querySelectorAll('input:checked')].map(input => ({
    event_id: Number(input.dataset.eventId), expected_evidence_version: Number(input.dataset.version),
  }));
  candidates.addEventListener('change', () => { if (!pendingRequest) submit.disabled = selected().length === 0; });
  mode.addEventListener('change', () => {
    if (pendingRequest) return;
    candidates.replaceChildren(); submit.disabled = true;
    say('范围已切换，请重新预览。');
  });
  preview.addEventListener('click', async () => {
    if (preview.disabled || !limit.reportValidity()) return;
    preview.disabled = quick.disabled = true; mode.disabled = true; submit.disabled = true; candidates.replaceChildren();
    const requestedMode = mode.value;
    say('正在检查' + modeLabels[requestedMode] + '…');
    try {
      const result = await window.RunPoller.request(endpoint + '/preview?limit=' + Number(limit.value) + '&mode=' + requestedMode);
      previewLimit = result.limit;
      previewMode = requestedMode;
      for (const item of result.candidates) {
        const row = node('article', ''); row.className = 'social-context-post';
        const label = node('label', ''); const check = document.createElement('input');
        check.type = 'checkbox'; check.dataset.eventId = item.event_id; check.dataset.version = item.expected_evidence_version;
        label.append(check, document.createTextNode(' ' + item.title)); row.append(label);
        const link = node('a', '查看事件 ↗'); link.href = '/events/' + item.event_id; link.target = '_blank'; link.rel = 'noopener noreferrer';
        row.append(node('p', `${item.related_securities.map(stock => stock.market + ':' + stock.symbol).join('、')} · 报道发布时间：${item.news_published_at || '未知'} · 原尝试 ${item.analysis_attempts} 次`), link);
        candidates.append(row);
      }
      say(`符合条件 ${result.total_eligible} 条，本次展示 ${result.candidates.length} 条，请选择要恢复的事件。` +
        (result.model_configured ? '' : ' 当前模型未配置，提交后会保留为待处理。'));
    } catch (error) { say('预览失败：' + error.message); }
    finally { preview.disabled = quick.disabled = false; mode.disabled = false; }
  });
  quick.addEventListener('click', () => {
    if (quick.disabled || !limit.reportValidity()) return;
    mode.value = 'recent_pending';
    storePending({mode: 'recent_pending', max_events: Number(limit.value), idempotency_key: requestKey()});
    submitBatch();
  });
  submit.addEventListener('click', () => {
    if (submit.disabled) return;
    if (!pendingRequest) {
      const selections = selected();
      if (!selections.length) return;
      storePending({selections, max_events: previewLimit, mode: previewMode, idempotency_key: requestKey()});
    }
    submitBatch();
  });
  async function submitBatch() {
    submit.disabled = quick.disabled = true; preview.disabled = true; limit.disabled = true; mode.disabled = true; candidates.inert = true;
    say('正在提交恢复批次…');
    try {
      const result = await post('/batches', pendingRequest);
      storePending(null); candidates.replaceChildren();
      say(`批次 #${result.id}：${labels[result.status] || result.status}。可以离开页面，进度会持续保存。`);
      submit.textContent = '恢复所选事件'; preview.disabled = false; limit.disabled = false; mode.disabled = false;
      await loadBatches();
    } catch (error) {
      // A transport/server error may follow a successful commit. Reuse the exact request.
      const definitive = [400, 404, 409, 422].includes(error.status);
      if (definitive) { storePending(null); preview.disabled = false; limit.disabled = false; mode.disabled = false; candidates.replaceChildren(); }
      submit.disabled = definitive;
      submit.textContent = definitive ? '恢复所选事件' : '确认上次提交结果';
      say(error.message + (definitive ? '。请重新预览后提交。' : '。提交结果未确认，重试会沿用原请求编号。'));
    } finally { candidates.inert = quick.disabled = Boolean(pendingRequest); }
  }
  function renderBatch(batch) {
    const card = node('article', ''); card.className = 'social-context-post'; card.dataset.batchId = batch.id;
    card.append(node('h4', `批次 #${batch.id} · ${modeLabels[batch.mode] || '历史失败分析'} · ${labels[batch.status] || batch.status}`));
    const counts = batch.counts;
    card.append(node('p', `共 ${counts.total} 条 · 完成 ${counts.completed} · 失败 ${counts.failed} · 跳过 ${counts.skipped} · 排队 ${counts.queued} · 运行 ${counts.running}`));
    if (batch.error) card.append(node('p', batch.error));
    if (batch.status === 'pending_model') card.append(node('p', '模型配置完成并重启服务后，待处理批次会继续执行。'));
    if (batch.status === 'interrupted' || (['completed', 'failed'].includes(batch.status) && batch.refresh_pending)) {
      const remaining = batch.status === 'interrupted' && batch.items.some(item => item.status === 'queued' ||
        (item.status === 'failed' && item.retryable && item.attempts < batch.attempt_limit));
      if (remaining || batch.refresh_pending) {
        const resume = node('button', remaining ? '继续剩余次数' : '补刷新快照');
        resume.type = 'button'; resume.className = 'secondary';
        if (!remaining) card.append(node('p', '分析已结束，仅更新快照，不增加分析次数。'));
        resume.addEventListener('click', async () => {
          resume.disabled = true;
          try { await post(`/batches/${batch.id}/resume`, {}); await loadBatches(); }
          catch (error) { say(error.message); resume.disabled = false; }
        }); card.append(resume);
      } else card.append(node('p', '没有可继续的分析：尝试次数已用尽或遇到不可重试错误。'));
    }
    const details = document.createElement('details'); details.append(node('summary', '查看逐条结果与原错误'));
    for (const item of batch.items) {
      const row = node('p', ''); const link = node('a', `事件 #${item.event_id}`); link.href = '/events/' + item.event_id;
      row.append(link, document.createTextNode(` · ${labels[item.status] || item.status} · 本批 ${item.attempts}/${batch.attempt_limit} 次`));
      row.append(node('small', ` 原模型：${item.original_state.model || '未记录'}；原错误：${item.original_state.error || '见候选分析错误'}；本次：${item.last_error || skipLabels[item.skip_reason] || item.skip_reason || '—'}`));
      details.append(row);
    }
    card.append(details); return card;
  }
  async function loadBatches() {
    if (loading || stopped) return;
    loading = true; refresh.disabled = true; clearTimeout(timer);
    try {
      const result = await window.RunPoller.request(endpoint + '/batches?limit=10');
      if (stopped) return;
      const open = new Set([...batches.querySelectorAll('details[open]')].map(detail => detail.closest('[data-batch-id]').dataset.batchId));
      batches.replaceChildren(...result.items.map(renderBatch));
      batches.querySelectorAll('[data-batch-id]').forEach(card => { if (open.has(card.dataset.batchId)) card.querySelector('details').open = true; });
      if (!result.items.length) batches.append(node('p', '尚无恢复批次。'));
      if (!document.hidden && result.items.some(batch => ['queued', 'running'].includes(batch.status))) timer = setTimeout(loadBatches, 3000);
    } catch (error) { say('批次进度读取失败，可点击刷新重试：' + error.message); }
    finally { loading = false; refresh.disabled = false; }
  }
  refresh.addEventListener('click', loadBatches);
  document.addEventListener('visibilitychange', () => { clearTimeout(timer); if (!document.hidden) loadBatches(); });
  window.addEventListener('pagehide', () => { stopped = true; clearTimeout(timer); });
  window.addEventListener('pageshow', event => { if (event.persisted) { stopped = false; loadBatches(); } });
  loadBatches();
})();
