"use strict";

const fileInput = document.querySelector("#image");
const dropZone = document.querySelector("#drop-zone");
const form = document.querySelector("#upload-form");

if (fileInput && dropZone) {
    const pickedFile = document.querySelector("#picked-file");
    const preview = document.querySelector("#local-preview");
    const pickedName = document.querySelector("#picked-name");
    const pickedSize = document.querySelector("#picked-size");
    const dropTitle = document.querySelector("#drop-title");

    function showFile(file) {
        if (!file) return;

        const transfer = new DataTransfer();
        transfer.items.add(file);
        fileInput.files = transfer.files;
        pickedName.textContent = file.name;
        pickedSize.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
        preview.src = URL.createObjectURL(file);
        pickedFile.hidden = false;
        dropZone.classList.add("has-file");
        dropTitle.textContent = "Scan selected";
    }

    fileInput.addEventListener("change", () => showFile(fileInput.files[0]));

    ["dragenter", "dragover"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.add("is-dragging");
        });
    });

    ["dragleave", "drop"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.remove("is-dragging");
        });
    });

    dropZone.addEventListener("drop", (event) => {
        const [file] = event.dataTransfer.files;
        if (file) showFile(file);
    });

    document.querySelector("#remove-file").addEventListener("click", () => {
        fileInput.value = "";
        preview.removeAttribute("src");
        pickedFile.hidden = true;
        dropZone.classList.remove("has-file");
        dropTitle.textContent = "Drop your scan here";
    });
}

if (form) {
    form.addEventListener("submit", () => {
        const button = document.querySelector("#submit-button");
        button.disabled = true;
        button.querySelector(".button-label").textContent = "Analyzing scan…";
        button.querySelector(".button-arrow").textContent = "···";
    });
}
