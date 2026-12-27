---
title: "My experience at Data Outpost 2026, a long way from home"
description: "Two days of workshops and talks on data, agents and evals in San Francisco, and how it compared to the events I usually go to in India."
pubDatetime: 2026-12-27T00:00:00Z
author: "Srihari Thyagarajan"
tags: ["data", "ai", "infrastructure", "conference", "workshop", "san-francisco"]
featured: false
draft: false
---

Here's my _slightly_ late (okay, more than slightly) recap of [Data Outpost](https://www.dataoutpost.ai/), a data and AI event held in San Francisco over two days in the first week of November. The 4th was for hands-on workshops and the 5th for talks. I like keeping up with the data and infra side of things (I contribute to [CocoIndex](https://github.com/cocoindex-io/cocoindex) and take a look at other tools every now and then), so I loved the mix of topics in the lineup, which was also what motivated me to go.

I usually write about [events closer to home](/tags/conference/), but I'd _always_ wanted to attend one in the Valley. This was also my second time in San Francisco, although the first barely counts since I was only there for a few hours. I had a few days this time around, and got to explore the city more broadly too (mostly the Bay Area, really) :)

<style>
.data-outpost-gallery {
  position: relative;
  margin: 1.5rem 0;
}
.data-outpost-gallery-scroll {
  display: flex;
  gap: 1rem;
  align-items: flex-start;
  overflow-x: auto;
  scroll-snap-type: x mandatory;
  scroll-behavior: smooth;
  -webkit-overflow-scrolling: touch;
  padding-bottom: 0.75rem;
  scrollbar-width: thin;
}
.data-outpost-gallery-scroll::-webkit-scrollbar {
  height: 6px;
}
.data-outpost-gallery-scroll::-webkit-scrollbar-track {
  background: transparent;
}
.data-outpost-gallery-scroll::-webkit-scrollbar-thumb {
  background: #888;
  border-radius: 3px;
}
.data-outpost-gallery-item {
  flex: 0 0 min(85%, 520px);
  scroll-snap-align: center;
}
.data-outpost-gallery-item img {
  width: 100%;
  height: 360px;
  border: 0;
  border-radius: 8px;
  object-fit: cover;
  display: block;
}
.data-outpost-gallery-item.data-outpost-portrait {
  flex-basis: 270px;
}
.data-outpost-gallery-item figcaption {
  padding: 0.4rem 0.5rem 0;
  font-size: 0.85rem;
  text-align: center;
}
.data-outpost-gallery-hint {
  text-align: center;
  font-size: 0.8rem;
  color: #888;
  margin-top: 0.25rem;
}
</style>

## Workshop day

The first day had [quite a bit to choose from](https://motherduck.com/blog/data-outpost-2026-workshops/), and the three I'd signed up for made for a full one.

I started with [The Next Data Stack Has No UI](https://www.dataoutpost.ai/#the-next-data-stack-has-no-ui-building-end-to-end-analytics-with-agents-and-ducks) by [Mehdi Ouazza](https://motherduck.com/authors/mehdi-ouazza/), one of the MotherDuck folks themselves (and a popular devrel at that!). It was a nice general walkthrough of working with data through a coding agent. We'd been sent the prerequisites and setup steps beforehand (with some time to sort things out on the day too), and I wouldn't have minded a _little_ more time with it.

After that came "The Agent Loop: From Traces to Patterns to Better Agents" by Izzy Hurley and Spencer Seale from [Braintrust](https://www.braintrust.dev/). It was on evals, which you've probably heard come up a _lot_ if you've been around anyone building agents of late (and for good reason), so it was nice to go over them with people who work on this every day.

The afternoon was for "LLM Inference for the World of Agents" by [Zain Hasan](https://ca.linkedin.com/in/zainhas) from [Together AI](https://www.together.ai/), and I _loved_ this one!! Zain knows this domain inside out, and the whole session was really well put together.

<div class="data-outpost-gallery">
  <div class="data-outpost-gallery-scroll">
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/venue-morning.jpeg" alt="People chatting at a long wooden table at the venue in the morning" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">The venue, first thing in the morning</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/motherduck-workshop.jpeg" alt="Attendees with laptops open during the MotherDuck workshop" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Laptops out for the MotherDuck workshop</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/between-workshops.jpeg" alt="Attendees around the coffee counter between workshops" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Between workshops (the coffee counter was a popular spot)</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/llm-inference-workshop.jpeg" alt="Zain Hasan speaking at the front of a full workshop room" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Zain getting us started on inference</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/workshop-day-evening.jpeg" alt="Attendees gathered around the bar in the evening" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">How day one wound down</figcaption>
    </figure>
  </div>
  <p class="data-outpost-gallery-hint">← scroll to see more →</p>
</div>

## The venue and the people

The venue ([Convene, at 100 Stockton](https://www.google.com/maps/search/?api=1&query=Convene+100+Stockton+San+Francisco)) was lovely too, with enough room to stand around and talk between workshops, which I did plenty of. I met some really nice people that way, and they're a big part of why I enjoyed the day (and the conference more broadly).

After a whole day indoors, I went for a stroll outside in the evening, and ended up doing the same the next day. It was a really nice way to see a bit of the city around the event, and taking the BART to and fro made it all _very_ convenient.

## Conference day

[Jordan Tigani](https://motherduck.com/authors/jordan-tigani/), MotherDuck's CEO, got the second day going with a nice intro called "Episode IV: A New Hope for Data". It came with its own Star Wars crawl _and_ a duck-print blazer, both of which you'll spot in the photos below.

I sat in on a few sessions after that (they're all [listed here](https://www.dataoutpost.ai/talks)). The AheadComputing one was _really_ good! They [design RISC-V CPUs](https://riscv.org/blog/former-intel-engineers-form-aheadcomputing-to-break-cpu-performance-limits-with-risc-v-design/) (yes, a chip company at a data event), and Ben Holtzman, who heads data there, gave a talk called ["Thinking Ahead: Everyone Deserves Better Data"](https://www.dataoutpost.ai/#thinking-ahead-everyone-deserves-better-data).

I spent a lot of the day with people, talking about what they were building (as I do at most of these). It was great meeting people in a setting like this.

<div class="data-outpost-gallery">
  <div class="data-outpost-gallery-scroll">
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/main-stage.jpeg" alt="A full room facing the main stage at Data Outpost" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Settling in before the keynote</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/keynote-crawl.jpeg" alt="A Star Wars style text crawl on the main stage screens" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">A Star Wars powered intro, ha!</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/jordan-tigani-keynote.jpeg" alt="Jordan Tigani on stage in a duck-print blazer" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Jordan Tigani and <em>the</em> blazer</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/erp-talk.jpeg" alt="Arnav Mishra on stage with a types of headaches meme on the screen" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Arnav Mishra (Doss) on ERPs</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/semantic-layer-talk.jpeg" alt="Sam Redfern at the podium with a list of takeaways on the screen" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Sam Redfern (Canva) with some takeaways on data agents</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/ai-at-scale-panel.jpeg" alt="Four panelists in conversation on the main stage" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">The panel on AI at scale</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/benn-stancil-talk.jpeg" alt="Benn Stancil on stage, seen from the back of a dark room" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">Benn Stancil welcoming us to Guess Town</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item">
      <img src="/images/data-outpost-2026/conference-day-evening.jpeg" alt="Attendees talking in small groups next to a sign that reads Spend your tokens" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">People catching up towards the evening</figcaption>
    </figure>
    <figure class="data-outpost-gallery-item data-outpost-portrait">
      <img src="/images/data-outpost-2026/view-from-venue.jpeg" alt="A San Francisco street at sunset, seen from a window at the venue" loading="lazy" style="margin: 0 !important" />
      <figcaption style="margin: 0 !important">The view from the venue as day two was coming to a close</figcaption>
    </figure>
  </div>
  <p class="data-outpost-gallery-hint">← scroll to see more →</p>
</div>

## Different from what I'm used to

It was definitely different from the smaller meetups I go to back home, and from the conferences too. It gave me a small glimpse of what an event in SF can look like (I'd have to attend a few more to know if they're all like this). With one company putting the whole thing together, it could easily have felt like two days of marketing, and it didn't.

It was a good event on the whole, and I'm so glad I got to attend one in the Valley :D
