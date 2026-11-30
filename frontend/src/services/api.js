export async function fetchCapabilities() {
  const res = await fetch("/api/system/capabilities");
  if (!res.ok) throw new Error(`Capabilities check failed (${res.status})`);
  return res.json();
}

export async function fetchReports() {
  const res = await fetch("/api/reports");
  if (!res.ok) throw new Error(`Failed to fetch reports (${res.status})`);
  return res.json();
}

export async function fetchReportById(runId) {
  const res = await fetch(`/api/reports/${encodeURIComponent(runId)}`);
  if (!res.ok) throw new Error(`Failed to load report ${runId} (${res.status})`);
  return res.json();
}

export async function runSyntheticDemo() {
  const res = await fetch("/api/analyze/demo", { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Demo failed (${res.status})`);
  }
  return res.json();
}

export async function runMultimodalUpload(formData) {
  const res = await fetch("/api/analyze/multimodal", {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Analysis failed (${res.status})`);
  }
  return res.json();
}
