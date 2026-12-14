const title = document.querySelector("#title");
const button = document.querySelector("#change-btn");

button.addEventListener("click", function() {
title.textContent = "Title changed by JavaScript!";
title.style.color = "green";
});