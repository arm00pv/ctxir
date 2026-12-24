class Ctxir < Formula
  desc "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
  homepage "https://github.com/arm00pv/ctxir"
  version "1.15.1"
  license "Apache-2.0"

  on_linux do
    url "https://github.com/arm00pv/ctxir/releases/download/v1.15.1/ctxir-bins-linux-x86_64.tar.gz"
    sha256 "8d46eb707b42d44b4cad07f95b838daa7a27cb51672da133c072cbb3fe8b0f41"
  end

  def install
    bin.install "ctxir"
    bin.install "ctxir-proxy"
  end

  test do
    assert_match "ctxir", shell_output("#{bin}/ctxir --help")
  end
end
