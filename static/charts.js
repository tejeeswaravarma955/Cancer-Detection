const chartDataElement = document.getElementById("chart-data");
const chartCanvas = document.getElementById("type-chart");

if (chartDataElement && chartCanvas && window.Chart) {
  const data = JSON.parse(chartDataElement.textContent);
  new window.Chart(chartCanvas, {
    type: "bar",
    data: {
      labels: data.labels,
      datasets: [{
        data: data.values,
        backgroundColor: "#54cfcb",
        borderRadius: 5,
        maxBarThickness: 36,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#718594", font: { size: 10 } } },
        y: { beginAtZero: true, ticks: { precision: 0, color: "#8999a5" }, grid: { color: "#edf2f4" } },
      },
    },
  });
}
