class Ctxir < Formula
  desc "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
  homepage "https://github.com/arm00pv/ctxir"
  version "1.18.0"
  license "Apache-2.0"

  on_linux do
    url "https://github.com/arm00pv/ctxir/releases/download/v1.18.0/ctxir-bins-linux-x86_64.tar.gz"
    sha256 "0b9bb902db1596601506f29263391f326698e6efa56ed69805eaf1114549c218"
  end

  def install
    bin.install "ctxir"
    bin.install "ctxir-proxy"
  end

  test do
    assert_match "ctxir", shell_output("#{bin}/ctxir --help")
  end
end
