module top(input clk,start,input [31:0] x,output reg [10:0] winner,output reg done);
reg [8:0] count;
wire [8:0] addr = start ? 0 : count;
wire [14:0] product;
wire available,load,complete,rejected,valid;
wire [3:0] slot;
wire signed [32:0] projection;
wire signed [43:0] margin;
wire signed [20:0] score;
wire [10:0] id;
reg [10:0] emitted;
reg signed [20:0] peak;
reg signed [43:0] best;
reg busy;
wire filling = addr<387;
wire exception = emitted>=1614;
wire launch = !filling && valid && exception && !busy && !done;
wire advance = filling || (!done && !launch && (!busy || complete));
wire signed [21:0] gap = score-peak;
wire [8:0] row = emitted-1614;
products front(clk,{2'b00,addr},x,available,product);
head back(clk,advance,filling,addr<3 ? 9'd0 : addr-9'd3,product,valid,id,score);
project transform(clk,start,x,load,slot,projection);
bank correct(clk,launch,load,slot,projection,gap,row,complete,rejected,margin);
always @(posedge clk) begin
  if(start) count <= 1;
  else if(count<387) count <= count+1;
  if(filling) begin
    emitted <= 0; busy <= 0; done <= 0;
    peak <= 21'h100000; winner <= 0; best <= 0;
  end else if(!done) begin
    if(launch) busy <= 1;
    if(valid && advance) begin
      emitted <= emitted+1;
      if(!exception) begin
        if(score>peak || (score==peak && id<winner)) begin
          peak <= score; winner <= id;
        end
      end else begin
        busy <= 0;
        if(!rejected && (margin>best || (margin==best && id<winner))) begin
          best <= margin; winner <= id;
        end
        if(emitted==2047) done <= 1;
      end
    end
  end
end
endmodule
