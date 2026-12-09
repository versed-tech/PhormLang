"""Python echo server for benchmarking. Usage: python bench_python_server.py [port]"""
import socketserver, sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 9998

class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        data = self.request.recv(64)
        self.request.sendall(data)

server = socketserver.ThreadingTCPServer(('127.0.0.1', port), EchoHandler)
server.serve_forever()
