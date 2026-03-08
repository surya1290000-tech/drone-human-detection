// Clock
function updateClock() {
    const clock = document.getElementById('clock');
    if (!clock) return;
    const now = new Date();
    const timeStr = now.toLocaleTimeString('en-US', { hour12: false });
    const dateStr = now.toLocaleDateString('en-US', { day: '2-digit', month: 'short', year: 'numeric' }).toUpperCase();
    clock.textContent = `${timeStr} | ${dateStr}`;
}
setInterval(updateClock, 1000);
updateClock();

// Stat card icon colors
document.querySelectorAll('.stat-card[data-color]').forEach(card => {
    const color = card.dataset.color;
    const colors = { green: '#00ff64', blue: '#00d4ff', orange: '#ff8c00', red: '#ff3355' };
    const icon = card.querySelector('.stat-icon');
    if (icon && colors[color]) {
        icon.style.background = `${colors[color]}15`;
        icon.style.borderColor = `${colors[color]}40`;
        icon.style.color = colors[color];
        card.querySelector('.stat-value').style.color = colors[color];
    }
});

// Animate stat numbers
document.querySelectorAll('.stat-value').forEach(el => {
    const target = parseInt(el.textContent);
    if (isNaN(target) || target === 0) return;
    let current = 0;
    const step = Math.ceil(target / 30);
    const timer = setInterval(() => {
        current = Math.min(current + step, target);
        el.textContent = current;
        if (current >= target) clearInterval(timer);
    }, 40);
});
