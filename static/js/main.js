// Aircraft Maintenance System - Main JavaScript

// Utility Functions
function showNotification(message, type = 'info') {
    // Simple notification system
    console.log(`[${type.toUpperCase()}] ${message}`);
}

// Smooth scroll to element
function scrollToElement(elementId) {
    const element = document.getElementById(elementId);
    if (element) {
        element.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

// Format number with commas
function formatNumber(num) {
    return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

// Format percentage
function formatPercent(num) {
    return `${(num * 100).toFixed(1)}%`;
}

// Initialize page
document.addEventListener('DOMContentLoaded', function() {
    console.log('Aircraft Maintenance System - Initialized');
    
    // Add any page-specific initialization here
    const currentPath = window.location.pathname;
    console.log(`Current Page: ${currentPath}`);
});

// Export functions if needed
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        showNotification,
        scrollToElement,
        formatNumber,
        formatPercent
    };
}
