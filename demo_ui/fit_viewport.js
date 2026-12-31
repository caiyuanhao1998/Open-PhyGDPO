(() => {
    function mount() {
        const header = document.getElementById("space-header");
        const workspace = document.getElementById("space-workspace");
        if (!header || !workspace) return false;
        const shell = header.closest(".gradio-container");
        const main = header.closest(".main.app");
        const content = header.parentElement;
        if (!main || !shell) return false;
        if (shell.dataset.viewportFit) return true;
        shell.dataset.viewportFit = "mounted";

        let visibleHeight = 0;
        let scheduled = false;
        let lastWidth = 0, lastHeight = 0, lastContent = -1;

        function fit() {
            scheduled = false;
            if (!visibleHeight || document.fullscreenElement || (window.visualViewport?.scale || 1) > 1.01) return;
            const width = shell.clientWidth;
            // Apply the page scale on top of the viewport fit.
            const pageScale = Number(getComputedStyle(main).getPropertyValue("--demo-scale")) || 1;
            const measure = () => content.getBoundingClientRect().height / pageScale;
            if (lastWidth === width && lastHeight === visibleHeight && Math.abs(measure() - lastContent) < 0.5) return;
            lastWidth = width;
            lastHeight = visibleHeight;
            shell.classList.toggle("short-viewport", visibleHeight < 510);
            shell.style.setProperty("--available-height", visibleHeight + "px");
            const style = getComputedStyle(shell);
            // Gradio also reserves space below its content when reporting the embed height to the Hub.
            const budget = visibleHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom) - 32;
            main.style.zoom = String(pageScale);
            if (budget > 0 && measure() > budget) {
                // Wrapping changes at each scale. Keep the largest scale that actually fits.
                let low = 0.2, high = 1;
                for (let i = 0; i < 7; i++) {
                    const scale = (low + high) / 2;
                    main.style.zoom = String(pageScale * scale);
                    if (measure() <= budget) low = scale;
                    else high = scale;
                }
                main.style.zoom = String(pageScale * low);
            }
            lastContent = measure();
        }

        function schedule() {
            if (!scheduled) {
                scheduled = true;
                requestAnimationFrame(fit);
            }
        }

        // hf.space runs in a cross-origin iframe which may be taller than the host window.
        const root = document.documentElement;
        const observer = new IntersectionObserver(([entry]) => {
            const visible = entry.intersectionRect;
            if (visible.height < 1 || visible.top > 1) return;
            visibleHeight = Math.floor(visible.height);
            schedule();
        }, {threshold: Array.from({length: 51}, (_, i) => i / 50)});
        observer.observe(root);
        new ResizeObserver(schedule).observe(content);
        window.addEventListener("resize", () => {
            observer.unobserve(root);
            observer.observe(root);
        });
        return true;
    }

    if (!mount()) {
        const onMount = new MutationObserver(() => { if (mount()) onMount.disconnect(); });
        onMount.observe(document.documentElement, {childList: true, subtree: true});
    }
})();
