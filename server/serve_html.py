# serve_html.py
import http.server
import socketserver
import webbrowser
import os

PORT = 8080
DIRECTORY = "."

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"✅ Server started at http://localhost:{PORT}")
    print(f"📁 Serving files from: {os.path.abspath(DIRECTORY)}")
    print("\n🌐 Opening browser...")
    webbrowser.open(f"http://localhost:{PORT}/index.html")
    print("\n🛑 Press Ctrl+C to stop the server")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Server stopped")