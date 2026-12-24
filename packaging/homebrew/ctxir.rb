class Ctxir < Formula
  desc "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
  homepage "https://github.com/arm00pv/ctxir"
  version "1.16.0"
  license "Apache-2.0"

  on_linux do
    url "https://github.com/arm00pv/ctxir/releases/download/v1.16.0/ctxir-bins-linux-x86_64.tar.gz"
    sha256 "76d45c9cab7e937b9d62a377692f8d1621e1ce42c39d32229fc0809f27f5d4ff"
  end

  def install
    bin.install "ctxir"
    bin.install "ctxir-proxy"
  end

  test do
    assert_match "ctxir", shell_output("#{bin}/ctxir --help")
  end
end
