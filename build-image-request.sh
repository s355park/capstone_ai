#!/usr/bin/env bash
# Build a RunPod request JSON from a local image file.
# Usage: ./build-image-request.sh /path/to/photo.jpg [output.json]
set -euo pipefail

IMG="${1:?usage: build-image-request.sh <image-path> [out.json]}"
OUT="${2:-image-request.json}"

case "${IMG##*.}" in
  jpg|jpeg|JPG|JPEG) MIME="image/jpeg" ;;
  png|PNG)           MIME="image/png"  ;;
  webp|WEBP)         MIME="image/webp" ;;
  *) echo "Unsupported extension for $IMG (use jpg/png/webp)" >&2; exit 1 ;;
esac

B64="$(base64 -i "$IMG" | tr -d '\n')"

cat > "$OUT" <<EOF
{
  "input": {
    "prompt": "Analyze the single garment in this image for wardrobe calibration. Return garment_type as Top or Bottom, a short display name, and exactly three tags in this order: primary_colour, pattern, fabric. Use lowercase tag values. Confidence must be between 0 and 1.",
    "image_url": "data:${MIME};base64,${B64}",
    "temperature": 0,
    "max_tokens": 256,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "garment",
        "strict": true,
        "schema": {
          "type": "object",
          "additionalProperties": false,
          "required": ["garment", "tags"],
          "properties": {
            "garment": {
              "type": "object",
              "additionalProperties": false,
              "required": ["garment_type", "name"],
              "properties": {
                "garment_type": {"type": "string", "enum": ["Top", "Bottom"]},
                "name": {"type": "string", "minLength": 1}
              }
            },
            "tags": {
              "type": "array",
              "minItems": 3,
              "maxItems": 3,
              "items": {
                "type": "object",
                "additionalProperties": false,
                "required": ["tag_key", "tag_val", "confidence"],
                "properties": {
                  "tag_key": {"type": "string", "enum": ["primary_colour", "pattern", "fabric"]},
                  "tag_val": {"type": "string", "minLength": 1},
                  "confidence": {"type": "number", "minimum": 0, "maximum": 1}
                }
              }
            }
          }
        }
      }
    }
  }
}
EOF

echo "Wrote $OUT ($(wc -c < "$OUT") bytes)"
