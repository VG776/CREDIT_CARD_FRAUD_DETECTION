// Tab switching
function switchTab(tabName) {
    // Hide all tabs
    const tabs = document.querySelectorAll('.tab-content');
    tabs.forEach(tab => tab.classList.remove('active'));
    
    // Remove active class from buttons
    const buttons = document.querySelectorAll('.tab-button');
    buttons.forEach(btn => btn.classList.remove('active'));
    
    // Show selected tab
    document.getElementById(tabName).classList.add('active');
    
    // Highlight button
    event.target.classList.add('active');
    
    // Load charts if analytics tab
    if (tabName === 'analytics') {
        loadCharts();
    }
}

// Make prediction
async function makePrediction() {
    const form = document.getElementById('predictionForm');
    const formData = new FormData(form);
    
    // Convert to JSON
    const data = {};
    for (let [key, value] of formData) {
        data[key] = isNaN(value) ? value : parseFloat(value);
    }
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayPrediction(result.prediction, result.contributions, data);
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Error making prediction');
    }
}

// Display prediction results
function displayPrediction(prediction, contributions, inputData) {
    // Risk Level
    const riskLevel = prediction.risk_level;
    const riskElement = document.getElementById('riskLevel');
    riskElement.textContent = riskLevel;
    riskElement.className = 'value ' + riskLevel.toLowerCase() + '-risk';
    
    // Decision
    const decision = prediction.prediction === 1 ? 'Likely Fraud' : 'Likely Legitimate';
    document.getElementById('decision').textContent = decision;
    
    // Probability
    const prob = (prediction.probability * 100).toFixed(2);
    document.getElementById('probability').textContent = prob + '%';
    
    // Device Trust
    document.getElementById('deviceTrust').textContent = Math.round(inputData.device_trust_score);
    
    // Raw Score
    document.getElementById('rawScore').textContent = prediction.raw_score.toFixed(6);
    
    // Contributions
    displayContributions(contributions);
}

// Display feature contributions
function displayContributions(contributions) {
    const container = document.getElementById('contributions');
    container.innerHTML = '';
    
    contributions.forEach(contrib => {
        const item = document.createElement('div');
        item.className = 'contribution-item';
        
        const direction = contrib.contribution > 0 ? '↑' : '↓';
        const color = contrib.contribution > 0 ? '#ff4444' : '#00ff00';
        
        item.innerHTML = `
            <span class="name">${contrib.feature}</span>
            <span class="value" style="color: ${color};">${direction} ${Math.abs(contrib.contribution).toFixed(5)}</span>
        `;
        
        container.appendChild(item);
    });
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    // Make initial prediction with default values
    setTimeout(() => {
        makePrediction();
    }, 500);
});

// ============================================================================
// CHARTS FUNCTIONALITY
// ============================================================================
let chartInstances = {};

async function loadCharts() {
    try {
        const response = await fetch('/chart-data');
        const data = await response.json();
        
        if (data.success) {
            renderCharts(data);
            const msg = document.getElementById('chartMessage');
            if (msg) msg.style.display = 'none';
        } else {
            console.error('Error loading chart data:', data.error);
        }
    } catch (error) {
        console.error('Error fetching chart data:', error);
    }
}

function renderCharts(data) {
    renderScoreDistributionChart(data.score_distribution);
    renderConfusionMatrixChart(data.confusion_matrix);
    renderCoefficientsChart(data.coefficients);
    renderMetricsChart(data.metrics);
}

function renderScoreDistributionChart(data) {
    const ctx = document.getElementById('scoreDistributionChart');
    if (!ctx) return;
    
    // Binning scores into histogram
    const bins = 20;
    const minScore = -0.1;
    const maxScore = 1.1;
    const binWidth = (maxScore - minScore) / bins;
    
    const fraudBins = Array(bins).fill(0);
    const legitBins = Array(bins).fill(0);
    
    data.fraud_scores.forEach(score => {
        const binIdx = Math.floor((score - minScore) / binWidth);
        if (binIdx >= 0 && binIdx < bins) fraudBins[binIdx]++;
    });
    
    data.legit_scores.forEach(score => {
        const binIdx = Math.floor((score - minScore) / binWidth);
        if (binIdx >= 0 && binIdx < bins) legitBins[binIdx]++;
    });
    
    const labels = Array.from({length: bins}, (_, i) => 
        (minScore + i * binWidth).toFixed(2)
    );
    
    if (chartInstances.scoreDistribution) {
        chartInstances.scoreDistribution.destroy();
    }
    
    chartInstances.scoreDistribution = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Fraudulent Transactions',
                    data: fraudBins,
                    backgroundColor: 'rgba(255, 68, 68, 0.6)',
                    borderColor: 'rgba(255, 68, 68, 1)',
                    borderWidth: 1
                },
                {
                    label: 'Legitimate Transactions',
                    data: legitBins,
                    backgroundColor: 'rgba(0, 255, 0, 0.4)',
                    borderColor: 'rgba(0, 255, 0, 1)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    labels: { color: '#e0e0e0' }
                }
            },
            scales: {
                y: {
                    ticks: { color: '#a0a0a0' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                x: {
                    ticks: { color: '#a0a0a0' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                }
            }
        }
    });
}

function renderConfusionMatrixChart(data) {
    const ctx = document.getElementById('confusionMatrixChart');
    if (!ctx) return;
    
    if (chartInstances.confusionMatrix) {
        chartInstances.confusionMatrix.destroy();
    }
    
    chartInstances.confusionMatrix = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['True Negative', 'False Positive', 'False Negative', 'True Positive'],
            datasets: [{
                label: 'Count',
                data: [data.tn, data.fp, data.fn, data.tp],
                backgroundColor: [
                    'rgba(0, 255, 0, 0.7)',
                    'rgba(255, 165, 0, 0.7)',
                    'rgba(255, 68, 68, 0.7)',
                    'rgba(68, 255, 68, 0.7)'
                ],
                borderColor: [
                    'rgba(0, 255, 0, 1)',
                    'rgba(255, 165, 0, 1)',
                    'rgba(255, 68, 68, 1)',
                    'rgba(68, 255, 68, 1)'
                ],
                borderWidth: 2
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        afterLabel: function(context) {
                            if (context.dataIndex === 0) return 'Correct negatives: ' + data.tn;
                            if (context.dataIndex === 1) return 'False alarms: ' + data.fp;
                            if (context.dataIndex === 2) return 'Missed frauds: ' + data.fn;
                            if (context.dataIndex === 3) return 'Caught frauds: ' + data.tp;
                        }
                    }
                }
            },
            scales: {
                x: {
                    ticks: { color: '#a0a0a0' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                y: {
                    ticks: { color: '#a0a0a0' }
                }
            }
        }
    });
}

function renderCoefficientsChart(coefficients) {
    const ctx = document.getElementById('coefficientsChart');
    if (!ctx) return;
    
    const top8 = coefficients.slice(0, 8);
    
    if (chartInstances.coefficients) {
        chartInstances.coefficients.destroy();
    }
    
    chartInstances.coefficients = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: top8.map(c => c.name.replace('merchant_category_', '')),
            datasets: [{
                label: 'Coefficient Value',
                data: top8.map(c => c.value),
                backgroundColor: top8.map(c => c.value > 0 ? 'rgba(255, 68, 68, 0.7)' : 'rgba(100, 200, 255, 0.7)'),
                borderColor: top8.map(c => c.value > 0 ? 'rgba(255, 68, 68, 1)' : 'rgba(100, 200, 255, 1)'),
                borderWidth: 2
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    ticks: { color: '#a0a0a0' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                y: {
                    ticks: { color: '#a0a0a0' }
                }
            }
        }
    });
}

function renderMetricsChart(metrics) {
    const ctx = document.getElementById('metricsChart');
    if (!ctx) return;
    
    if (chartInstances.metrics) {
        chartInstances.metrics.destroy();
    }
    
    chartInstances.metrics = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1 Score'],
            datasets: [{
                label: 'Model Performance',
                data: [
                    metrics.accuracy * 100,
                    metrics.sensitivity * 100,
                    metrics.specificity * 100,
                    metrics.precision * 100,
                    metrics.f1_score * 100
                ],
                borderColor: 'rgba(0, 200, 200, 1)',
                backgroundColor: 'rgba(0, 200, 200, 0.2)',
                borderWidth: 2,
                pointBackgroundColor: 'rgba(0, 200, 200, 1)',
                pointBorderColor: '#0a0e27',
                pointBorderWidth: 2
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    labels: { color: '#e0e0e0' }
                }
            },
            scales: {
                r: {
                    beginAtZero: true,
                    min: 0,
                    max: 100,
                    ticks: { color: '#a0a0a0' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                }
            }
        }
    });
}
