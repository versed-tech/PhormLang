#!/usr/bin/env bash
# The TLS tests' and benchmarks' server certificate: self-signed, for localhost and 127.0.0.1,
# ten years. A TEST credential -- its private key is public, in this directory -- never a real
# one. Writes, beside this script:
#   localhost.crt.pem  the certificate (what a client trusts: tls_trust_file)
#   localhost.key.pem  its private key (the Linux server's, with the certificate)
#   localhost.pfx      both, for the Windows server (SChannel), password "phorm-test"
# Run from anywhere with OpenSSL 3 on the path (WSL or Linux): bash make_test_cert.sh
set -eu
cd "$(dirname "$0")"
openssl req -x509 -newkey rsa:2048 -sha256 -days 3650 -nodes \
    -keyout localhost.key.pem -out localhost.crt.pem \
    -subj "/CN=localhost" \
    -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" \
    -addext "keyUsage=digitalSignature,keyEncipherment" \
    -addext "extendedKeyUsage=serverAuth"
openssl pkcs12 -export -inkey localhost.key.pem -in localhost.crt.pem \
    -out localhost.pfx -passout pass:phorm-test -name localhost
