/**
 * @file    usart1_ref.c
 * @brief   Reference USART1 (115200 8N1) & ISR hook for SIMCom A7670C integration.
 *          Copy the IRQ hook into your project's Core/Src/stm32f1xx_it.c
 *          (do not compile this file directly if CubeMX already generates usart.c).
 */

#if 0
#include "drv_sim_at.h"

/* 1. CubeMX USART1 settings:
 *    - Mode: Asynchronous (PA9 = TX, PA10 = RX)
 *    - BaudRate: 115200 bps, 8N1, No Flow Control
 *    - NVIC: USART1 global interrupt enabled (Preemption Priority = 1)
 *    - GPIO PB5: Output Push-Pull, Initial Level = Low (2N3904 -> A7670C RST)
 */

/* 2. Paste into Core/Src/stm32f1xx_it.c inside USER CODE BEGIN USART1_IRQn 0 */
void USART1_IRQHandler(void)
{
  /* USER CODE BEGIN USART1_IRQn 0 */
  drv_sim_at_usart1_isr();
  return;
  /* USER CODE END USART1_IRQn 0 */
}
#endif
