#ifndef SMS_PORT_H
#define SMS_PORT_H
#include <stdint.h>
#include <stdbool.h>
/* D implements these hooks; all calls must be nonblocking. */
void sms_port_init(void);
void sms_port_update(uint32_t now);
void sms_port_request(uint8_t number, bool recovery);
void sms_port_cancel(void);
bool sms_port_done(void);
bool sms_port_submitted(void);
bool sms_port_ok(void);
bool sms_port_busy(void);
bool sms_port_remote_ack(void);
#endif
