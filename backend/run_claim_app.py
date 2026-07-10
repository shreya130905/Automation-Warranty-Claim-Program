from __future__ import annotations

from pathlib import Path

try:
    from backend.integrated_product_claim import integrated_claim_check
except ImportError:
    from integrated_product_claim import integrated_claim_check


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ask_optional(prompt: str) -> str | None:
    value = input(prompt).strip()
    return value or None


def resolve_image_path(value: str | None) -> Path | None:
    if not value:
        return None

    path = Path(value.strip('"'))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def ask_yes_no(prompt: str, default: bool = False) -> bool:
    suffix = "Y/n" if default else "y/N"
    value = input(f"{prompt} ({suffix}): ").strip().lower()
    if not value:
        return default
    return value in {"y", "yes"}


def main() -> None:
    print("Sony Product Warranty Claim")
    print("===========================")
    print("Enter only image path and user ID.")
    print()

    image = resolve_image_path(
        ask_optional("Enter image path, e.g. test_images\\back_label.jpg: ")
    )
    user_id = ask_optional("Enter user ID, e.g. U039: ")

    if not image:
        print("Image path is required.")
        return
    if not user_id:
        print("User ID is required.")
        return

    print()
    integrated_claim_check(
        image=image,
        user_id=user_id,
        name=None,
        phone=None,
        email=None,
        model_name=None,
        product_id=None,
        run_cnn=False,
        allow_without_sony_text=False,
    )


if __name__ == "__main__":
    main()
