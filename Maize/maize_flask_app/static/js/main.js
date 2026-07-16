document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predict-form");
    const imageInput = document.getElementById("image-input");
    const imagePreview = document.getElementById("image-preview");
    const uploadPlaceholder = document.getElementById("upload-placeholder");
    const predictBtn = document.getElementById("predict-btn");
    const resetBtn = document.getElementById("reset-btn");
    const clearHistoryBtn = document.getElementById("clear-history-btn");
    const progressWrap = document.getElementById("progress-wrap");
    const statusLine = document.getElementById("status-line");
    const formError = document.getElementById("form-error");

    const cnnPredictionEl = document.getElementById("cnn-prediction");
    const cnnConfidenceEl = document.getElementById("cnn-confidence");
    const reportBox = document.getElementById("report-box");
    const historyBody = document.getElementById("history-body");

    let chart = null;

    // ---- Image preview ----
    imageInput.addEventListener("change", () => {
        const file = imageInput.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.classList.remove("hidden");
            uploadPlaceholder.classList.add("hidden");
        };
        reader.readAsDataURL(file);
        setStatus(`Image selected: ${file.name}`, "muted");
    });

    // ---- Form submit ----
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        hideError();

        const formData = new FormData(form);

        setLoading(true);
        setStatus("Predicting... please wait.", "muted");

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData,
            });
            const data = await response.json();

            if (!response.ok) {
                showError(data.error || "Prediction failed.");
                setStatus("Prediction failed.", "bad");
                return;
            }

            renderResult(data);
        } catch (err) {
            showError("A network error occurred: " + err.message);
            setStatus("Prediction failed.", "bad");
        } finally {
            setLoading(false);
        }
    });

    // ---- Reset ----
    resetBtn.addEventListener("click", () => {
        form.reset();
        imagePreview.src = "";
        imagePreview.classList.add("hidden");
        uploadPlaceholder.classList.remove("hidden");
        cnnPredictionEl.textContent = "--";
        cnnConfidenceEl.textContent = "--";
        reportBox.textContent = "Waiting for prediction...";
        hideError();
        setStatus("Form reset. Ready for a new prediction.", "muted");
        if (chart) {
            chart.destroy();
            chart = null;
        }
    });

    // ---- Clear history ----
    clearHistoryBtn.addEventListener("click", async () => {
        await fetch("/reset-history", { method: "POST" });
        historyBody.innerHTML = "";
    });

    // ---- Render helpers ----
    function setLoading(isLoading) {
        predictBtn.disabled = isLoading;
        progressWrap.classList.toggle("hidden", !isLoading);
    }

    function setStatus(message, kind) {
        statusLine.textContent = message;
        const colors = {
            muted: "#607D8B",
            good: "#2E7D32",
            bad: "#C62828",
        };
        statusLine.style.color = colors[kind] || colors.muted;
    }

    function showError(message) {
        formError.textContent = message;
        formError.classList.remove("hidden");
    }

    function hideError() {
        formError.textContent = "";
        formError.classList.add("hidden");
    }

    function renderResult(data) {
        cnnPredictionEl.textContent = data.image_prediction;
        cnnConfidenceEl.textContent = `${data.confidence.toFixed(2)} %`;

        const statusClass = data.is_match ? "good" : "bad";
        const lines = [];

        // ---- English section ----
        lines.push({ text: "=========== MAIZE GROWTH REPORT (English) ===========\n", cls: "heading" });
        lines.push({ text: `Prediction Time     : ${data.timestamp}\n` });
        lines.push({ text: `Sensor Prediction    : ${data.sensor_prediction}  (${data.sensor_day_range})\n` });
        lines.push({ text: `Image Prediction     : ${data.image_prediction}  (${data.image_day_range})\n` });
        lines.push({ text: `Days After Sowing    : ${data.days_after_sowing}\n` });
        lines.push({ text: `NAS Confidence       : ${data.confidence.toFixed(2)} %\n` });
        lines.push({ text: "Overall Status       : " });
        lines.push({ text: `${data.status}\n`, cls: statusClass });
        lines.push({ text: `Decision             : ${data.decision}\n` });

        if (data.timeline) {
            lines.push({ text: "\nGrowth Timeline Analysis:\n", cls: "heading" });
            lines.push({ text: `   Status: ${data.timeline.direction_label_en}\n`, cls: data.timeline.direction === "delayed" ? "bad" : "good" });
            lines.push({ text: `   ${data.timeline.narrative_en}\n` });
        }

        lines.push({ text: "\nRecommendation(s)    :\n" });
        data.recommendations_en.forEach((item) => {
            lines.push({ text: `   • ${item}\n` });
        });
        lines.push({ text: "Fertilizer Guidance  :\n" });
        lines.push({ text: `   • ${data.fertilizer_note_en}\n` });
        lines.push({ text: "   (Based on the image-observed growth stage; adjust to local soil test results.)\n" });

        // ---- Tamil section ----
        lines.push({ text: "\n========= சோள வளர்ச்சி அறிக்கை (தமிழ்) =========\n", cls: "heading" });
        lines.push({ text: `கணிப்பு நேரம்         : ${data.timestamp}\n` });
        lines.push({ text: `சென்சார் கணிப்பு        : ${data.sensor_prediction_ta}  (${data.sensor_day_range})\n` });
        lines.push({ text: `படக் கணிப்பு           : ${data.image_prediction_ta}  (${data.image_day_range})\n` });
        lines.push({ text: `விதைத்த நாட்கள்         : ${data.days_after_sowing}\n` });
        lines.push({ text: `NAS நம்பகத்தன்மை       : ${data.confidence.toFixed(2)} %\n` });
        lines.push({ text: "ஒட்டுமொத்த நிலை       : " });
        lines.push({ text: `${data.status_ta}\n`, cls: statusClass });
        lines.push({ text: `முடிவு                : ${data.decision_ta}\n` });

        if (data.timeline) {
            lines.push({ text: "\nவளர்ச்சி காலவரிசை பகுப்பாய்வு:\n", cls: "heading" });
            lines.push({ text: `   நிலை: ${data.timeline.direction_label_ta}\n`, cls: data.timeline.direction === "delayed" ? "bad" : "good" });
            lines.push({ text: `   ${data.timeline.narrative_ta}\n` });
        }

        lines.push({ text: "\nபரிந்துரை(கள்)        :\n" });
        data.recommendations_ta.forEach((item) => {
            lines.push({ text: `   • ${item}\n` });
        });
        lines.push({ text: "உர வழிகாட்டுதல்       :\n" });
        lines.push({ text: `   • ${data.fertilizer_note_ta}\n` });
        lines.push({ text: "   (படத்தில் கண்ட வளர்ச்சி நிலையை அடிப்படையாகக் கொண்டது; உள்ளூர் மண் பரிசோதனை முடிவுகளுக்கு ஏற்ப சரிசெய்யவும்.)\n" });
        lines.push({ text: "========================================================\n", cls: "heading" });

        reportBox.innerHTML = "";
        lines.forEach((line) => {
            const span = document.createElement("span");
            if (line.cls) span.className = line.cls;
            span.textContent = line.text;
            reportBox.appendChild(span);
        });

        setStatus(`Prediction complete at ${data.timestamp}.`, data.is_match ? "good" : "bad");

        renderChart(data.stage_order, data.rf_probabilities, data.cnn_probabilities);
        renderHistory(data.history);
    }

    function renderChart(stageOrder, rfProbs, cnnProbs) {
        const allStages = [...stageOrder];
        Object.keys(rfProbs).concat(Object.keys(cnnProbs)).forEach((stage) => {
            if (!allStages.includes(stage)) allStages.push(stage);
        });

        const rfValues = allStages.map((s) => rfProbs[s] || 0);
        const cnnValues = allStages.map((s) => cnnProbs[s] || 0);

        const ctx = document.getElementById("comparison-chart").getContext("2d");
        if (chart) chart.destroy();

        chart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: allStages,
                datasets: [
                    {
                        label: "Sensor (RF)",
                        data: rfValues,
                        backgroundColor: "#2E7D32",
                    },
                    {
                        label: "Image (CNN)",
                        data: cnnValues,
                        backgroundColor: "#FB8C00",
                    },
                ],
            },
            options: {
                responsive: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        title: { display: true, text: "Probability (%)" },
                    },
                    x: {
                        ticks: { autoSkip: false, maxRotation: 40, minRotation: 40 },
                    },
                },
                plugins: {
                    legend: { position: "top" },
                    title: { display: true, text: "Growth Stage Probability by Model" },
                },
            },
        });
    }

    function renderHistory(history) {
        historyBody.innerHTML = "";
        history.forEach((entry) => {
            const tr = document.createElement("tr");
            tr.className = entry.is_match ? "good-row" : "bad-row";
            tr.innerHTML = `
                <td>${entry.time}</td>
                <td>${entry.sensor_prediction}</td>
                <td>${entry.image_prediction}</td>
                <td>${entry.confidence.toFixed(2)} %</td>
                <td>${entry.status}</td>
                <td>${entry.status_ta || ""}</td>
            `;
            historyBody.appendChild(tr);
        });
    }
});
