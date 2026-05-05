import sys
import os

# Ensure the backend utils map correctly when executing from the root directory
backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend')
if backend_dir not in sys.path:
    sys.path.append(backend_dir)

from backend.app import app

if __name__ == '__main__':
    import threading
    import webbrowser
    import time
    
    # Auto-open browser
    def open_browser():
        time.sleep(1.5) # Wait for server to boot
        webbrowser.open_new("http://localhost:5000")
        
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run server
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
