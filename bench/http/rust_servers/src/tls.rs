// The servers' TLS configuration: the certificate and key in `dir` (scripts/testdata/tls's test
// ones, localhost.crt.pem and localhost.key.pem), with rustls' defaults (aws-lc-rs, TLS 1.2 and
// 1.3), as http_compare's --tls passes them to every server.

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use std::sync::Arc;

pub fn server_config(dir: &str) -> Arc<rustls::ServerConfig> {
    let certs: Vec<CertificateDer<'static>> =
        CertificateDer::pem_file_iter(format!("{}/localhost.crt.pem", dir))
            .expect("cannot read the certificate")
            .map(|c| c.expect("a bad certificate"))
            .collect();
    let key = PrivateKeyDer::from_pem_file(format!("{}/localhost.key.pem", dir))
        .expect("cannot read the private key");
    let config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .expect("no protocol versions")
    .with_no_client_auth()
    .with_single_cert(certs, key)
    .expect("the key is not the certificate's");
    Arc::new(config)
}
