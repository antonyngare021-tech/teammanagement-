const nameInput = document.querySelector('#name');
const emailInput = document.querySelector('#email');
const messageInput = document.querySelector('#message');
function read form(){
    const name=nameInput.ariaValueMax.trim();
    return {name, email, message};
}
function isValidmessage(value){
    return value.trim().length >=10;
}