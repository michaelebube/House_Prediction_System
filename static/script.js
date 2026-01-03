// House Price Prediction Frontend Script

document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('prediction-form');
    const predictBtn = document.getElementById('predict-btn');
    const sampleBtn = document.getElementById('sample-btn');
    const resultContainer = document.getElementById('result-container');
    const errorContainer = document.getElementById('error-container');
    const predictedPrice = document.getElementById('predicted-price');
    const confidenceInfo = document.getElementById('confidence-info');
    const errorMessage = document.getElementById('error-message');
    const btnText = predictBtn.querySelector('.btn-text');
    const btnLoader = predictBtn.querySelector('.btn-loader');

    // Sample data based on California Housing Dataset
    const sampleData = {
        MedInc: 8.3252,
        HouseAge: 41,
        AveRooms: 6.984,
        AveBedrms: 1.024,
        Population: 322,
        AveOccup: 2.556,
        Latitude: 37.88,
        Longitude: -122.23
    };

    // Load sample data into form
    sampleBtn.addEventListener('click', function() {
        Object.keys(sampleData).forEach(key => {
            const input = document.getElementById(key);
            if (input) {
                input.value = sampleData[key];
            }
        });
        hideMessages();
    });

    // Form submission handler
    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        hideMessages();
        setLoading(true);

        // Collect form data
        const formData = {
            MedInc: parseFloat(document.getElementById('MedInc').value),
            HouseAge: parseFloat(document.getElementById('HouseAge').value),
            AveRooms: parseFloat(document.getElementById('AveRooms').value),
            AveBedrms: parseFloat(document.getElementById('AveBedrms').value),
            Population: parseFloat(document.getElementById('Population').value),
            AveOccup: parseFloat(document.getElementById('AveOccup').value),
            Latitude: parseFloat(document.getElementById('Latitude').value),
            Longitude: parseFloat(document.getElementById('Longitude').value)
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            });

            const data = await response.json();

            if (response.ok) {
                showResult(data);
            } else {
                showError(data.detail || 'An error occurred while making the prediction.');
            }
        } catch (error) {
            showError('Failed to connect to the server. Please try again.');
            console.error('Error:', error);
        } finally {
            setLoading(false);
        }
    });

    // Form reset handler
    form.addEventListener('reset', function() {
        hideMessages();
    });

    // Helper functions
    function setLoading(isLoading) {
        predictBtn.disabled = isLoading;
        btnText.style.display = isLoading ? 'none' : 'inline';
        btnLoader.style.display = isLoading ? 'inline' : 'none';
    }

    function showResult(data) {
        predictedPrice.textContent = data.predicted_price_formatted;
        confidenceInfo.textContent = data.confidence_info;
        resultContainer.style.display = 'block';
        errorContainer.style.display = 'none';
        
        // Scroll to result
        resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function showError(message) {
        errorMessage.textContent = message;
        errorContainer.style.display = 'block';
        resultContainer.style.display = 'none';
    }

    function hideMessages() {
        resultContainer.style.display = 'none';
        errorContainer.style.display = 'none';
    }

    // Check API health on load
    async function checkHealth() {
        try {
            const response = await fetch('/health');
            const data = await response.json();
            
            if (!data.model_loaded) {
                showError('Warning: Model not loaded. Please train the model first by running train_model.py');
            }
        } catch (error) {
            console.error('Health check failed:', error);
        }
    }

    checkHealth();
});
