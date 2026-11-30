import {
  fetchCapabilities,
  fetchReports,
  fetchReportById,
  runSyntheticDemo,
  runMultimodalUpload,
} from "/src/services/api.js";
import { renderCapabilities, renderHistory, renderReport } from "/src/components/renderers.js";

const statusStrip = document.getElementById("system-status-strip");
const historyEl = document.getElementById("history-list");
const actionStatus = document.getElementById("action-status");
const emptyHero = document.getElementById("empty-hero");
const reportView = document.getElementById("report-view");
const btnAnalyze = document.getElementById("btn-analyze");
const btnDemo = document.getElementById("btn-demo");

function setBusy(busy, msg = "") {
  btnAnalyze.disabled = busy;
  btnDemo.disabled = busy;
  if (msg) {
    actionStatus.textContent = msg;
    actionStatus.classList.remove("hidden");
  } else {
    actionStatus.classList.add("hidden");
  }
}

function showReport(report) {
  emptyHero.classList.add("hidden");
  reportView.classList.remove("hidden");
  renderReport(report);
}

async function refreshHistory() {
  try {
    const data = await fetchReports();
    renderHistory(historyEl, data.reports, async (runId) => {
      setBusy(true, `Loading run ${runId}...`);
      try {
        const rep = await fetchReportById(runId);
        showReport(rep);
        setBusy(false);
      } catch (e) {
        setBusy(false, e.message);
      }
    });
  } catch (e) {
    historyEl.innerHTML = `<p class="muted">${e.message}</p>`;
  }
}

["image", "video", "audio"].forEach((mod) => {
  const input = document.getElementById(`input-${mod}`);
  const label = document.getElementById(`name-${mod}`);
  input.addEventListener("change", () => {
    label.textContent = input.files.length ? input.files[0].name : `No ${mod} selected`;
  });
});

document.getElementById("analyze-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const formData = new FormData(ev.target);
  const hasFile = ["image", "video", "audio"].some((k) => {
    const f = document.getElementById(`input-${k}`).files;
    return f && f.length > 0;
  });
  if (!hasFile) {
    setBusy(false, "Select at least one image, video, or audio file — or click Run Live Synthetic Demo.");
    return;
  }

  setBusy(true, "Running TRUTHNET multimodal forensic pipeline...");
  try {
    const report = await runMultimodalUpload(formData);
    showReport(report);
    setBusy(false);
    await refreshHistory();
  } catch (e) {
    setBusy(false, e.message);
  }
});

btnDemo.addEventListener("click", async () => {
  setBusy(true, "Executing live synthetic demo across TRUTHNET pipelines...");
  try {
    const report = await runSyntheticDemo();
    showReport(report);
    setBusy(false);
    await refreshHistory();
  } catch (e) {
    setBusy(false, e.message);
  }
});

document.getElementById("btn-refresh-history").addEventListener("click", refreshHistory);

async function init() {
  try {
    const caps = await fetchCapabilities();
    renderCapabilities(statusStrip, caps);
  } catch (e) {
    statusStrip.innerHTML = `<span class="pill pill-red">Backend Offline: ${e.message}</span>`;
  }
  await refreshHistory();
}

init();
