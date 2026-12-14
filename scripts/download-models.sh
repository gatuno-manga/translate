#!/usr/bin/env bash
# Downloads the pinned model weights and fonts used by the pipeline into ./models.
# Every artifact is pinned by revision and verified by sha256 so a rebuild can
# never silently swap a model.
set -euo pipefail

MODELS_DIR="${1:-models}"
HF="https://huggingface.co"

# repo|revision|file|sha256|license
ARTIFACTS=(
  "ogkalu/comic-text-and-bubble-detector|16e8a622f91fabc6b5b65c96d32d1183f8843546|detector.onnx|065744e91c0594ad8663aa8b870ce3fb27222942eded5a3cc388ce23421bd195|apache-2.0"
  "ogkalu/comic-text-and-bubble-detector|16e8a622f91fabc6b5b65c96d32d1183f8843546|detector_int8.onnx|b5022ad46416b6fe4f88b0cc082cfd2ff5b1cfc624088c2f19879485493f5913|apache-2.0"
  "mayocream/manga-ocr-onnx|24b12778d85800835e2ca409236de281b8ab7b9f|encoder_model.onnx|15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f|apache-2.0"
  "mayocream/manga-ocr-onnx|24b12778d85800835e2ca409236de281b8ab7b9f|decoder_model.onnx|ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8|apache-2.0"
  "mayocream/manga-ocr-onnx|24b12778d85800835e2ca409236de281b8ab7b9f|vocab.txt|5cb5c5586d98a2f331d9f8828e4586479b0611bfba5d8c3b6dadffc84d6a36a3|apache-2.0"
  "PaddlePaddle/PP-OCRv5_mobile_det_onnx|e6f4fa85f00e168c862bc462aebca69eef9b3d3d|inference.onnx|a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d|apache-2.0"
  "PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx|3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b|inference.onnx|b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f|apache-2.0"
  "PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx|3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b|inference.yml|27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067|apache-2.0"
  "PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx|89d3a50e2c27e2e7cceeab0e944c25c807d5db4f|inference.onnx|7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498|apache-2.0"
  "PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx|89d3a50e2c27e2e7cceeab0e944c25c807d5db4f|inference.yml|0bbe984570f597af3638e50bdf2e8276f3ab26a61966096538b3b0d1849f5c84|apache-2.0"
  "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx|5c6f574b8e2230adf4287b33e736d71b9fabd28e|inference.onnx|92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08|apache-2.0"
  "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx|5c6f574b8e2230adf4287b33e736d71b9fabd28e|inference.yml|f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998|apache-2.0"
  "ogkalu/lama-manga-onnx-dynamic|ee4ed4a8447b6730fc41d34f90876b6c48af925a|lama-manga-dynamic.onnx|de31ffa5ba26916b8ea35319f6c12151ff9654d4261bccf0583a69bb095315f9|apache-2.0"
)

FONT_URL="https://raw.githubusercontent.com/google/fonts/97b86ff6f36da243cc5de16185f9e82eebec2970/ofl/comicneue/ComicNeue-Bold.ttf"
FONT_SHA="3e7e5fccfd7e0788f317b43312151c1bd5cf058c9697a8d83eac3939050bd61e"
FONT_LICENSE_URL="https://raw.githubusercontent.com/google/fonts/97b86ff6f36da243cc5de16185f9e82eebec2970/ofl/comicneue/OFL.txt"
FONT_LICENSE_SHA="7c38a22e5878e60fe423360553e63dd7be23d29f1f60336034935dbfc96e8320"

fetch() {
  local url="$1" dest="$2" sha="$3"
  if [[ -f "$dest" ]] && echo "$sha  $dest" | sha256sum --check --status; then
    echo "ok      $dest"
    return
  fi
  echo "fetch   $dest"
  mkdir -p "$(dirname "$dest")"
  curl --fail --location --silent --show-error --output "$dest.part" "$url"
  echo "$sha  $dest.part" | sha256sum --check --status || {
    echo "sha256 mismatch for $dest" >&2
    rm -f "$dest.part"
    exit 1
  }
  mv "$dest.part" "$dest"
}

for entry in "${ARTIFACTS[@]}"; do
  IFS='|' read -r repo rev file sha _license <<<"$entry"
  fetch "$HF/$repo/resolve/$rev/$file" "$MODELS_DIR/$repo/$file" "$sha"
done

fetch "$FONT_URL" "$MODELS_DIR/fonts/ComicNeue-Bold.ttf" "$FONT_SHA"
fetch "$FONT_LICENSE_URL" "$MODELS_DIR/fonts/ComicNeue-OFL.txt" "$FONT_LICENSE_SHA"
