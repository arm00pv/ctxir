class Ctxir < Formula
  desc "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
  homepage "https://github.com/arm00pv/ctxir"
  version "1.17.1"
  license "Apache-2.0"

  on_linux do
    url "https://github.com/arm00pv/ctxir/releases/download/v1.17.1/ctxir-bins-linux-x86_64.tar.gz"
    sha256 "0afb8a4f9476527bc5d44b4c52f7e50670b6ca0bada87e95683117258ee9df0b"
  end

  def install
    bin.install "ctxir"
    bin.install "ctxir-proxy"
  end

  test do
    assert_match "ctxir", shell_output("#{bin}/ctxir --help")
  end
end
