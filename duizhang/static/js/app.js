document.addEventListener("DOMContentLoaded", () => {
    const evalForm = document.getElementById("eval-form");
    const quickForm = document.getElementById("quick-form");
    const resultsDiv = document.getElementById("results");
    const quickResultDiv = document.getElementById("quick-result");

    if (evalForm) {
        evalForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const formData = new FormData(evalForm);
            resultsDiv.innerHTML = "<p>Evaluating... Please wait.</p>";
            try {
                const response = await fetch("/api/evaluate", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(Object.fromEntries(formData)),
                });
                const data = await response.json();
                if (data.success) {
                    resultsDiv.innerHTML = `<pre>${JSON.stringify(data, null, 2)}</pre>`;
                } else {
                    resultsDiv.innerHTML = `<p style="color: var(--error);">Error: ${data.error}</p>`;
                }
            } catch (err) {
                resultsDiv.innerHTML = `<p style="color: var(--error);">Request failed: ${err.message}</p>`;
            }
        });
    }

    if (quickForm) {
        quickForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const formData = new FormData(quickForm);
            quickResultDiv.innerHTML = "<p>Generating...</p>";
            try {
                const response = await fetch("/api/generate", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(Object.fromEntries(formData)),
                });
                const data = await response.json();
                if (data.success) {
                    quickResultDiv.innerHTML = `<p><strong>Generated:</strong> ${data.generated}</p>`;
                } else {
                    quickResultDiv.innerHTML = `<p style="color: var(--error);">Error: ${data.error}</p>`;
                }
            } catch (err) {
                quickResultDiv.innerHTML = `<p style="color: var(--error);">Request failed: ${err.message}</p>`;
            }
        });
    }
});
