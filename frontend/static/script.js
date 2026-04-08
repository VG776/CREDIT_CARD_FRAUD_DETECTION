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
