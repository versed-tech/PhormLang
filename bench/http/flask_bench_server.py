"""Flask server equivalent to server_demo.phorm. Usage: python flask_bench_server.py [port] [workers]
Requires: pip install flask uvicorn

Served the way Flask is deployed, not by its development server: a production server
with `workers` processes, so it gets the parallelism every other stack in
bench/http/http_compare.phorm gets. One process is one GIL, so threads would not do it.
gunicorn does not run on Windows; uvicorn serves a WSGI app (interface="wsgi") with real
worker processes on both platforms, and HTTP/1.1 keep-alive as the other stacks speak it."""
import sys
from flask import Flask, request, jsonify

app = Flask(__name__)


# server_demo's use(cors), and the header every other stack sends.
@app.after_request
def cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


@app.get("/")
def handle_home():
    return "<h1>Welcome to Phorm!</h1><p>A web server written in Phorm.</p>", 200, {"Content-Type": "text/html"}

@app.get("/hello")
def handle_hello():
    name = request.args.get("name", "World")
    return f"Hello, {name}!", 200, {"Content-Type": "text/plain"}

@app.get("/api/users")
def handle_users():
    return jsonify(["alice", "bob", "charlie"])

@app.post("/api/echo")
def handle_echo():
    return request.get_data(as_text=True), 200, {"Content-Type": "text/plain"}

if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9091
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    # A third argument, a directory: HTTPS with the certificate there (scripts/testdata/tls).
    tls_dir = sys.argv[3] if len(sys.argv) > 3 else None
    tls = {"ssl_certfile": tls_dir + "/localhost.crt.pem",
           "ssl_keyfile": tls_dir + "/localhost.key.pem"} if tls_dir else {}
    # An import string, not the object: uvicorn's worker processes import the app themselves.
    uvicorn.run("flask_bench_server:app", interface="wsgi", host="127.0.0.1", port=port,
                workers=workers, log_level="error", access_log=False,
                server_header=False, date_header=False,   # the other stacks send neither
                **tls)
