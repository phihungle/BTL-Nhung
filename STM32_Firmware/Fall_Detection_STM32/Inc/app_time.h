#ifndef APP_TIME_H
#define APP_TIME_H
#include <stdint.h>
#include <stdbool.h>
void app_time_init(void);
uint32_t app_tick(void);
void app_watchdog_feed(void);
bool app_button_event(uint32_t now);
#endif
