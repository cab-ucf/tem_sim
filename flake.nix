{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { nixpkgs, ... }:
    let
      forAll = f: nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (s: f nixpkgs.legacyPackages.${s});
    in {
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [ cargo rustc rust-analyzer ];
          # wgpu (Vulkan, or GL via EGL) and winit (Wayland, X11) dlopen these at runtime; NixOS has no global
          # lib path. libvulkan = vulkan-loader, libEGL/libGL = libglvnd; vendor drivers live in /run/opengl-driver.
          LD_LIBRARY_PATH = "/run/opengl-driver/lib:" + pkgs.lib.makeLibraryPath (with pkgs; [
            vulkan-loader libglvnd wayland libxkbcommon xorg.libX11 xorg.libXcursor xorg.libXi xorg.libXrandr
          ]);
        };
      });
    };
}
