document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('loanForm');
    const incomeInput = document.getElementById('Income_Annum');
    const loanInput = document.getElementById('Loan_Amount');
    const tenureInput = document.getElementById('Tenure_Months');
    const cibilInput = document.getElementById('CIBIL_Score');
    const incomeError = document.getElementById('incomeError');
    const loanError = document.getElementById('loanError');
    const tenureError = document.getElementById('tenureError');
    const cibilError = document.getElementById('cibilError');

    // Form validation
    if (form) {
        form.addEventListener('submit', function(event) {
            let valid = true;

            // Reset error messages
            incomeError.style.display = 'none';
            loanError.style.display = 'none';
            tenureError.style.display = 'none';
            cibilError.style.display = 'none';

            // Validate inputs
            if (incomeInput.value <= 0) {
                incomeError.style.display = 'block';
                valid = false;
            }
            if (loanInput.value <= 0) {
                loanError.style.display = 'block';
                valid = false;
            }
            if (tenureInput.value < 1 || tenureInput.value > 360) {
                tenureError.style.display = 'block';
                valid = false;
            }
            if (cibilInput.value < 300 || cibilInput.value > 900) {
                cibilError.style.display = 'block';
                valid = false;
            }

            if (!valid) {
                event.preventDefault();
            }
        });
    }

});