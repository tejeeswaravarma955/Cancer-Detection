const input = document.getElementById("image-input");
const zone = document.getElementById("drop-zone");

if (input && zone) {
  const placeholder = document.getElementById("upload-placeholder");
  const previewWrap = document.getElementById("preview-wrap");
  const preview = document.getElementById("image-preview");
  const filename = document.getElementById("image-filename");
  const remove = document.getElementById("remove-image");
  const maxBytes = 8 * 1024 * 1024;
  const allowed = ["image/jpeg", "image/png"];

  function showFile(file) {
    if (!file) return;
    if (!allowed.includes(file.type) || file.size > maxBytes) {
      input.value = "";
      window.alert(file.size > maxBytes ? "Choose an image smaller than 8 MB." : "Choose a JPG, JPEG, or PNG image.");
      return;
    }
    preview.src = URL.createObjectURL(file);
    filename.textContent = file.name;
    placeholder.classList.add("hidden");
    previewWrap.classList.remove("hidden");
  }

  input.addEventListener("change", () => showFile(input.files[0]));
  remove.addEventListener("click", () => {
    URL.revokeObjectURL(preview.src);
    preview.removeAttribute("src");
    input.value = "";
    previewWrap.classList.add("hidden");
    placeholder.classList.remove("hidden");
  });
  ["dragenter", "dragover"].forEach((eventName) => zone.addEventListener(eventName, (event) => {
    event.preventDefault();
    zone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((eventName) => zone.addEventListener(eventName, (event) => {
    event.preventDefault();
    zone.classList.remove("dragging");
  }));
  zone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (!file) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    showFile(file);
  });
}
