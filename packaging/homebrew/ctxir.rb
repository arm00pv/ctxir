class Ctxir < Formula
  desc "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
  homepage "https://github.com/arm00pv/ctxir"
  version "1.17.0"
  license "Apache-2.0"

  on_linux do
    url "https://github.com/arm00pv/ctxir/releases/download/v1.17.0/ctxir-bins-linux-x86_64.tar.gz"
    sha256 "c4e8d8849eb9f596caa5ca81f0767d524d85916b82e1655c085a8a9f206de211"
  end

  def install
    bin.install "ctxir"
    bin.install "ctxir-proxy"
  end

  test do
    assert_match "ctxir", shell_output("#{bin}/ctxir --help")
  end
end
