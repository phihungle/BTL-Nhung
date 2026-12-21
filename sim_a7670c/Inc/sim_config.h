#ifndef SIM_CONFIG_H
#define SIM_CONFIG_H

#include <stdint.h>

/* ===================== SIM A7670C TIMING & RETRY ======================= */
#define APP_N_SMS_TOTAL             (4U)        /* 1 initial + 3 reminders */
#define APP_SMS_RETRY_MAX           (3U)        /* Max 3 attempts per SMS */
#define APP_SMS_CMD_TIMEOUT_MS      (1000UL)    /* AT+CMGF=1 timeout */
#define APP_SMS_PROMPT_TIMEOUT_MS   (2000UL)    /* Wait '>' timeout */
#define APP_SMS_NET_TIMEOUT_MS      (15000UL)   /* Wait +CMGS/OK timeout */

#define APP_SIM_BOOT_PULSE_MS       (600UL)     /* PB5 NPN pulse to boot/reset */
#define APP_SIM_RESET_PULSE_MS      (200UL)     /* Hard reset pulse on failure */
#define APP_SIM_BOOT_WAIT_MS        (6000UL)    /* Wait boot after RST pulse */
#define APP_SIM_AT_PROBE_MS         (1500UL)    /* Initial AT probe timeout */
#define APP_SIM_CREG_POLL_MS        (2000UL)    /* Poll AT+CEREG? interval */

/* Relative phone number (replace xxxxxx with actual digits before flashing) */
#define APP_RELATIVE_PHONE          "+84968xxxxxx"
#define APP_RELATIVE_PHONE_LAST9    "968xxxxxx"

#endif /* SIM_CONFIG_H */
