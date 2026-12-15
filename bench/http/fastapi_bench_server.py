"""FastAPI server equivalent to server_demo.phorm. Usage: python fastapi_bench_server.py [port] [workers]
Requires: pip install fastapi uvicorn

`workers` uvicorn processes, so it gets the parallelism every other stack in
bench/http/http_compare.phorm gets (one process is one event loop and one GIL)."""
import sys
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, HTMLResponse, JSONResponse

app = FastAPI()


# server_demo's use(cors), and the header every other stack sends. A pure ASGI middleware:
# FastAPI's CORSMiddleware adds the header only to a request carrying Origin, which the
# load client does not send, and @app.middleware("http") costs a task per request.
class Cors:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_cors(message):
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", [])) + [(b"access-control-allow-origin", b"*")]
            await send(message)

        await self.app(scope, receive, send_cors)


app.add_middleware(Cors)


@app.get("/", response_class=HTMLResponse)
def handle_home():
    return "<h1>Welcome to Phorm!</h1><p>A web server written in Phorm.</p>"

@app.get("/hello", response_class=PlainTextResponse)
def handle_hello(name: str = "World"):
    return f"Hello, {name}!"

@app.get("/api/users", response_class=JSONResponse)
def handle_users():
    return ["alice", "bob", "charlie"]

@app.post("/api/echo", response_class=PlainTextResponse)
async def handle_echo(request: Request):
    body = await request.body()
    return body.decode()

if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9091
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    # A third argument, a directory: HTTPS with the certificate there (scripts/testdata/tls).
    tls_dir = sys.argv[3] if len(sys.argv) > 3 else None
    tls = {"ssl_certfile": tls_dir + "/localhost.crt.pem",
           "ssl_keyfile": tls_dir + "/localhost.key.pem"} if tls_dir else {}
    # An import string, not the object: uvicorn's worker processes import the app themselves.
    uvicorn.run("fastapi_bench_server:app", host="127.0.0.1", port=port, workers=workers,
                log_level="error", access_log=False,
                server_header=False, date_header=False,   # the other stacks send neither
                **tls)
