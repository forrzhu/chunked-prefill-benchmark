const workload = document.querySelector('#workload');
const client = document.querySelector('#client');
const status = document.querySelector('#status');
const metrics = document.querySelector('#metrics');

function median(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const midpoint = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[midpoint] : (sorted[midpoint - 1] + sorted[midpoint]) / 2;
}

function setOptions(control, options) {
  control.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
}

function render(data) {
  const [caseId, length] = workload.value.split('/');
  const index = Number(client.value);
  const rows = data.runs.filter(run => run.case_id === caseId && run.prompt_tokens === Number(length));
  const keys = ['ttft_ms', 'tbt_ms_p50', 'tbt_ms_max', 'kv_bytes'];
  metrics.replaceChildren(...data.systems.map(system => {
    const clients = rows.filter(run => run.system_id === system.id).map(run => run.clients[index]);
    const row = document.createElement('tr');
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = system.label;
    row.append(label);
    for (const key of keys) {
      const value = median(clients.map(sample => sample[key]));
      const cell = row.insertCell();
      cell.textContent = value === null ? '—' : (key === 'kv_bytes' ? value / 1e6 : value).toFixed(key === 'kv_bytes' ? 2 : 1);
    }
    return row;
  }));
}

try {
  const response = await fetch('../results/measurements.json');
  if (!response.ok) throw new Error('Measurements unavailable');
  const data = await response.json();
  const lengths = data.source.workload.prompt_token_targets;
  const [short, long] = data.source.workload.mixed_prompt_tokens;
  setOptions(workload, [
    ['mixed/' + long, 'Two clients · ' + short + ' and ' + long + ' tokens'],
    ...lengths.map(length => ['single/' + length, 'One client · ' + length + ' tokens']),
  ]);
  function updateClients() {
    setOptions(client, workload.value.startsWith('mixed/')
      ? [[0, 'Short request'], [1, 'Long request']]
      : [[0, 'Only request']]);
    render(data);
  }
  workload.addEventListener('change', updateClients);
  client.addEventListener('change', () => render(data));
  updateClients();
} catch {
  status.textContent = 'Could not load measurements. Open the dashboard through a local HTTP server.';
}
