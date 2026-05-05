document.addEventListener('DOMContentLoaded', () => {
    const videoElement = document.getElementById('videoElement');
    const videoPlaceholder = document.getElementById('videoPlaceholder');
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    const gestureOutput = document.getElementById('gestureOutput');
    const confidenceOutput = document.getElementById('confidenceOutput');
    const voiceToggle = document.getElementById('voiceToggle');

    let isStreaming = false;
    let pollInterval = null;
    let lastSpokenGesture = "-";

    const synth = window.speechSynthesis;

    startBtn.addEventListener('click', async () => {
        try {
            await fetch('/start', { method: 'POST' });
            
            isStreaming = true;
            startBtn.classList.add('hidden');
            stopBtn.classList.remove('hidden');
            videoPlaceholder.classList.add('hidden');
            videoElement.classList.remove('hidden');
            
            // Append timestamp to avoid caching issues
            videoElement.src = `/video_feed?t=${new Date().getTime()}`;

            startPolling();
        } catch (error) {
            console.error("Error starting camera:", error);
        }
    });

    stopBtn.addEventListener('click', async () => {
        try {
            await fetch('/stop', { method: 'POST' });
            
            isStreaming = false;
            stopBtn.classList.add('hidden');
            startBtn.classList.remove('hidden');
            videoElement.classList.add('hidden');
            videoPlaceholder.classList.remove('hidden');
            videoElement.src = "";
            
            if(pollInterval) clearInterval(pollInterval);
            
            gestureOutput.textContent = "-";
            confidenceOutput.textContent = "0%";
            setTimeout(() => { gestureOutput.style.color = '#fff'; }, 300);

        } catch (error) {
            console.error("Error stopping camera:", error);
        }
    });

    function startPolling() {
        if(pollInterval) clearInterval(pollInterval);
        
        pollInterval = setInterval(async () => {
            if(!isStreaming) return;
            try {
                const response = await fetch('/predict');
                const data = await response.json();
                
                updateMetrics(data.gesture, data.confidence);
                handleVoice(data.gesture);

            } catch (err) {
                console.error("Poll error:", err);
            }
        }, 500); // Poll 2 times a second
    }

    function updateMetrics(gesture, confidence) {
        gestureOutput.textContent = gesture;
        confidenceOutput.textContent = `${confidence}%`;

        if (gesture !== "-" && gesture !== "Unknown" && confidence > 5) {
            gestureOutput.style.color = '#00e5ff';
            gestureOutput.style.textShadow = '0 0 10px rgba(0, 229, 255, 0.5)';
        } else {
            gestureOutput.style.color = '#fff';
            gestureOutput.style.textShadow = 'none';
        }
    }

    function handleVoice(gesture) {
        if (!voiceToggle.checked) return;
        if (gesture === "-" || gesture === "Unknown") {
            lastSpokenGesture = gesture;
            return;
        }

        // Only speak if gesture changed to prevent spamming
        if (gesture !== lastSpokenGesture) {
            lastSpokenGesture = gesture;
            
            if(synth.speaking) {
                synth.cancel();
            }

            const utterThis = new SpeechSynthesisUtterance(gesture);
            utterThis.pitch = 1;
            utterThis.rate = 1;
            synth.speak(utterThis);
        }
    }
});
