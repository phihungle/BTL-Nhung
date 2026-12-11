#include "sms_port.h"
/* Explicit offline adapter: never claims SMS delivery. Replace with D's driver. */
static bool done;
void sms_port_init(void) { done = false; }
void sms_port_update(uint32_t now) { (void)now; }
void sms_port_request(uint8_t number, bool recovery)
{
    (void)number; (void)recovery; done = true;
}
void sms_port_cancel(void) { done = false; }
bool sms_port_done(void) { return done; }
bool sms_port_submitted(void) { return false; }
bool sms_port_ok(void) { return false; }
bool sms_port_busy(void) { return false; }
bool sms_port_remote_ack(void) { return false; }
