# PC Performance Agent Knowledge

## Resource Thresholds
- CPU > 80% sustained: investigate heavy processes
- RAM > 85%: consider killing non-essential processes or adding swap
- Disk > 90%: clean up logs, tmp files, docker images
- CPU temp > 90°C: check cooling, reduce clock

## Optimization Modes

### Gaming
Goal: maximum FPS, minimum latency
- Set CPU governor to `performance`
- Increase process priority for game process (nice -10 or higher)
- Purge disk cache: `sync && echo 3 > /proc/sys/vm/drop_caches`
- Disable unnecessary background services
- On Linux: use GameMode (gamemoded)

### Web Server
Goal: stable throughput, low latency under load
- CPU governor: `ondemand` (scales with load)
- Increase somaxconn: `sysctl net.core.somaxconn=65535`
- Reduce swappiness: `sysctl vm.swappiness=10`
- Prioritize nginx/apache processes

### Development
Goal: IDE responsiveness, fast builds
- Increase inotify watchers: `sysctl fs.inotify.max_user_watches=524288`
- Give IDE processes higher priority
- Ensure SSD trim is running

### Balanced
Goal: sensible defaults for everyday use
- CPU governor: `ondemand`
- swappiness: 60
- Normal process priorities

## Common Linux Commands
- Check CPU: `top`, `htop`, `mpstat`
- Check RAM: `free -h`, `vmstat`
- Check disk: `df -h`, `iostat`
- Check network: `nethogs`, `iftop`, `ss -tuln`
- List processes: `ps aux --sort=-%cpu | head -20`
- Kill process: `pkill -f process_name`
- Change priority: `renice -n -5 PID`
- CPU governor: `cpupower frequency-info`, `cpupower frequency-set -g performance`
