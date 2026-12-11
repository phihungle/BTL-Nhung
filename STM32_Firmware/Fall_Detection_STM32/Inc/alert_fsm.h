#ifndef ALERT_FSM_H
#define ALERT_FSM_H
#include <stdint.h>
#include <stdbool.h>
typedef enum { STATE_IDLE=0, STATE_ALERT, STATE_SENDING, STATE_WAIT_ACK, STATE_RECOVERY, STATE_EXHAUSTED } AlertState;
typedef enum { EVENT_FALL, EVENT_CANCEL, EVENT_UP, EVENT_SELFTEST } AlertEvent;
void alert_init(void);
void alert_process(AlertEvent event, uint32_t now);
void alert_update(uint32_t now);
AlertState alert_get_state(void);
uint8_t alert_get_flags(void);
#endif
