"""Open the demo on this computer:  python serve.py"""
import functools, http.server, os, webbrowser

class Handler(http.server.SimpleHTTPRequestHandler):
    # some Windows setups serve .js as plain text, which browsers refuse to run
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json"}
    def log_message(self, *a): pass

if __name__ == "__main__":
    docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 8000), functools.partial(Handler, directory=docs))
    print("Demo running at http://localhost:8000   (Ctrl+C to stop)")
    webbrowser.open("http://localhost:8000")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
